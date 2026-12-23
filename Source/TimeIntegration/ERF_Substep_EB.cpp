
#include <ERF_TI_fast_headers.H>
#include <ERF_EBRedistribute.H>

using namespace amrex;

namespace {
/**
 * Volume-weighted average of a cell-centered value onto the z-face between two cells.
 * Returns the open cell's value when the other is covered, and zero when both are.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real eb_face_avg (Real phi_lo, Real phi_hi, Real alpha_lo, Real alpha_hi) noexcept
{
    Real asum = alpha_lo + alpha_hi;
    return (asum > zero) ? (alpha_lo * phi_lo + alpha_hi * phi_hi) / asum : zero;
}

/**
 * Gradient times dx of a cell-centered value at the face between cells m1 (low side) and c0
 * (high side), along one horizontal direction, with the same stencils as the slow step
 * (compute_gradp_xy, EB branch). The values and covered flags are given for cells m3 ... p2.
 *   - both cells open: centered, c0 - m1;
 *   - c0 covered: one-sided from the low side, m3 - 3 m2 + 2 m1 if m2, m3 are open,
 *     else m1 - m2 if m2 is open, else zero;
 *   - m1 covered: the mirror image from the high side.
 * Covered cells hold no value (theta_extrap is zero there), so a stencil never reaches one.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real eb_horiz_grad (Real t_m3, Real t_m2, Real t_m1, Real t_c0, Real t_p1, Real t_p2,
                    bool cov_m3, bool cov_m2, bool cov_m1, bool cov_c0, bool cov_p1, bool cov_p2) noexcept
{
    if (cov_c0) {
        if (!cov_m2 && !cov_m3) { return t_m3 - three*t_m2 + two*t_m1; }
        if (!cov_m2)            { return t_m1 - t_m2; }
        return zero;
    }
    if (cov_m1) {
        if (!cov_p1 && !cov_p2) { return three*t_p1 - t_p2 - two*t_c0; }
        if (!cov_p1)            { return t_p1 - t_c0; }
        return zero;
    }
    return t_c0 - t_m1;
}
}

/**
 * Function for computing the fast RHS with Embedded Boundaries (EB) and flat/constant-dz mesh.
 *
 * EB analogue of erf_substep_NS. Covered cells and faces are not modified, and the vertical
 * flux divergence is the cut-cell form (a^z_{k+1} F_{k+1} - a^z_k F_k) / (alpha_k dz).
 *
 * The bottom face of a column (cell below covered) has zero area, so it is an identity row in
 * the solve and its W'' is evaluated explicitly afterwards.
 *
 * State redistribution (SRD) is applied to the horizontal flux divergence R^xy of rho'' and
 * Theta'' before the solve, with the perturbation at the start of the substep as the reference
 * state, and the same redistributed R^xy is used in the solve and in the update. The slow RHS is
 * redistributed once per stage by the caller; the vertical (implicit) terms are not redistributed.
 *
 * @param[in   ]  step  which fast time step within each Runge-Kutta step
 * @param[in   ]  nrk   which Runge-Kutta step
 * @param[in   ]  level level of resolution
 * @param[in   ]  finest_level finest level of resolution
 * @param[in   ]  S_slow_rhs slow RHS computed in erf_slow_rhs_pre
 * @param[in   ]  S_prev   if step == 0 this is S_old, else the previous fast solution
 * @param[in   ]  S_stage_data solution at previous RK stage
 * @param[in   ]  S_stage_prim primitive variables at previous RK stage
 * @param[in   ]  pi_stage   Exner function at previous RK stage
 * @param[in   ]  fast_coeffs coefficients for the tridiagonal solve
 * @param[  out]  S_data    current solution
 * @param[inout]  lagged_delta_rt
 * @param[inout]  avg_xmom: time-averaged x-momentum for updating slow variables
 * @param[inout]  avg_ymom: time-averaged y-momentum for updating slow variables
 * @param[inout]  avg_zmom: time-averaged z-momentum for updating slow variables
 * @param[in   ]  cc_src  source terms for conserved variables
 * @param[in   ]  xmom_src source terms for x-momentum
 * @param[in   ]  ymom_src source terms for y-momentum
 * @param[in   ]  zmom_src source terms for z-momentum
 * @param[in   ]  geom container for geometric information
 * @param[in   ]  gravity magnitude of gravity
 * @param[in   ]  dtau fast time step
 * @param[in   ]  beta_s coefficient for implicit fraction of the solve
 * @param[in   ]  facinv inverse factor for time-averaging the momenta
 * @param[in   ]  mapfac vector of map factors
 * @param[inout]  fr_as_crse YAFluxRegister at level l / l+1 interface
 * @param[inout]  fr_as_fine YAFluxRegister at level l-1 / l interface
 * @param[in   ]  l_use_moisture whether moisture is active
 * @param[in   ]  l_reflux should we add fluxes to the FluxRegisters?
 * @param[in   ]  l_real_bc real-data lateral boundaries: zero horizontal pressure gradient on the
 *                lateral domain faces at level 0
 * @param[in   ]  sinesq_stag_d Rayleigh damping profile on the w-faces (nullptr if not used)
 * @param[in   ]  l_damp_coef Rayleigh damping coefficient
 * @param[inout]  cf_fluxes coarse/fine face fluxes: recorded here on a coarse level, imposed on a fine one
 * @param[in   ]  lateral_walls whether the xlo, xhi, ylo and yhi faces are walls (zero normal velocity)
 * @param[in   ]  bcrec_d boundary conditions of the cell-centered state (device), for the SRD slopes
 * @param[in   ]  ebfact EB factories (cell-centered and staggered)
 */
void erf_substep_EB (int step, int nrk,
                     int level, int finest_level,
                     Vector<MultiFab>& S_slow_rhs,
                     const Vector<MultiFab>& S_prev,
                     Vector<MultiFab>& S_stage_data,
                     const  MultiFab & S_stage_prim,
                     const  MultiFab & qt,
                     const  MultiFab & pi_stage,
                     const  MultiFab & fast_coeffs,
                     Vector<MultiFab>& S_data,
                     MultiFab& lagged_delta_rt,
                     MultiFab& avg_xmom,
                     MultiFab& avg_ymom,
                     MultiFab& avg_zmom,
                     const MultiFab& cc_src,
                     const MultiFab& xmom_src,
                     const MultiFab& ymom_src,
                     const MultiFab& zmom_src,
                     const Geometry geom,
                     const Real gravity,
                     amrex::Gpu::DeviceVector<amrex::Real>& /*stretched_dz_d*/,
                     const Real dtau, const Real beta_s,
                     const Real facinv,
                     Vector<std::unique_ptr<MultiFab>>& mapfac,
                     YAFluxRegister* fr_as_crse,
                     YAFluxRegister* fr_as_fine,
                     bool l_use_moisture,
                     bool l_reflux,
                     bool l_real_bc,
                     const amrex::Real* sinesq_stag_d,
                     const Real l_damp_coef,
                     const CFFaceFluxes& cf_fluxes,
                     const GpuArray<bool,4>& lateral_walls,
                     const BCRec* bcrec_d,
                     const eb_& ebfact)
{
    //
    // NOTE: for step > 0, S_data and S_prev point to the same MultiFab data!!
    //

    BL_PROFILE_REGION("erf_substep_EB()");

    Real beta_1 = myhalf * (one - beta_s);  // multiplies explicit terms
    Real beta_2 = myhalf * (one + beta_s);  // multiplies implicit terms

    Real beta_d = Real(0.1);

    Real RvOverRd = R_v / R_d;

    bool l_rayleigh_impl_for_w = (sinesq_stag_d != nullptr);

    const Real* dx = geom.CellSize();
    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();

    Real dxi = dxInv[0];
    Real dyi = dxInv[1];
    Real dzi = dxInv[2]; // EB is always constant dz

    const Box& domain = geom.Domain();
    auto const domlo  = lbound(domain);
    auto const domhi  = ubound(domain);

    // Lateral faces of the domain
    int ilo = domlo.x;
    int ihi = domhi.x + 1;
    int jlo = domlo.y;
    int jhi = domhi.y + 1;

    // As in erf_substep_NS, the normal momentum on a lateral wall face (slip, no-slip, symmetry
    // or surface layer) is kept at its stage value, so no mass passes through the wall
    const bool wall_xlo = lateral_walls[0];
    const bool wall_xhi = lateral_walls[1];
    const bool wall_ylo = lateral_walls[2];
    const bool wall_yhi = lateral_walls[3];

    const auto& ba = S_stage_data[IntVars::cons].boxArray();
    const auto& dm = S_stage_data[IntVars::cons].DistributionMap();

    MultiFab Delta_rho_theta(        ba                , dm, 1, 1);
    MultiFab Delta_rho_w    (convert(ba,IntVect(0,0,1)), dm, 1, IntVect(1,1,0));

    // rho'' at the start of the substep, for the explicit W'' at the bottom face of a column
    // (S_prev and S_data are the same data for step > 0, so it must be saved here)
    MultiFab Delta_rho      (        ba                , dm, 1, 0);

    MultiFab     coeff_A_mf(fast_coeffs, make_alias, 0, 1);
    MultiFab inv_coeff_B_mf(fast_coeffs, make_alias, 1, 1);
    MultiFab     coeff_C_mf(fast_coeffs, make_alias, 2, 1);
    MultiFab     coeff_P_mf(fast_coeffs, make_alias, 3, 1);
    MultiFab     coeff_Q_mf(fast_coeffs, make_alias, 4, 1);


    // 3 ghost cells for the one-sided horizontal pressure gradient next to covered cells (reaches i-3)
    MultiFab extrap(S_data[IntVars::cons].boxArray(),S_data[IntVars::cons].DistributionMap(),1,3);
    extrap.setVal(zero);
    // R^xy of rho'' and Theta'', redistributed (cell-centered; Rho_comp and RhoTheta_comp)
    MultiFab temp_rhs(ba, dm, 2, 0);
    MultiFab temp_cur_xmom(S_stage_data[IntVars::xmom].boxArray(),S_stage_data[IntVars::xmom].DistributionMap(),1,0);
    MultiFab temp_cur_ymom(S_stage_data[IntVars::ymom].boxArray(),S_stage_data[IntVars::ymom].DistributionMap(),1,0);

    // Initialize temp_cur momenta to stage values so covered faces are unmodified
    MultiFab::Copy(temp_cur_xmom, S_stage_data[IntVars::xmom], 0, 0, 1, 0);
    MultiFab::Copy(temp_cur_ymom, S_stage_data[IntVars::ymom], 0, 0, 1, 0);

    AMREX_ALWAYS_ASSERT(nrk > 0 || step == 0);

    // *************************************************************************
    // First set up Delta_rho_theta and Delta_rho_w
    // *************************************************************************
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(S_stage_data[IntVars::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Array4<const Real>& prev_cons  = S_prev[IntVars::cons].const_array(mfi);
        const Array4<const Real>& prev_zmom  = S_prev[IntVars::zmom].const_array(mfi);

        const Array4<const Real>& stage_cons = S_stage_data[IntVars::cons].const_array(mfi);
        const Array4<const Real>& stage_zmom = S_stage_data[IntVars::zmom].const_array(mfi);

        const Array4<Real>& prev_drho_w     = Delta_rho_w.array(mfi);
        const Array4<Real>& prev_drho_theta = Delta_rho_theta.array(mfi);
        const Array4<Real>& lagged_arr      = lagged_delta_rt.array(mfi);
        const Array4<Real>& theta_extrap    = extrap.array(mfi);
        const Array4<const Real>& prim      = S_stage_prim.const_array(mfi);

        // EB: cell-centered volume fraction (used to mask covered cells)
        const Array4<const EBCellFlag>& flag_c = (ebfact.get_const_factory())->getMultiEBCellFlagFab()[mfi].const_array();

        Box gbx = mfi.growntilebox(1);
        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            // EB: skip covered cells
            if (flag_c(i,j,k).isCovered()) {

                theta_extrap(i,j,k) = zero;
                lagged_arr(i,j,k)   = zero;
                prev_drho_theta(i,j,k) = zero;

            } else {

                prev_drho_theta(i,j,k) = prev_cons(i,j,k,RhoTheta_comp) - stage_cons(i,j,k,RhoTheta_comp);

                if (step == 0) {
                    theta_extrap(i,j,k) = prev_drho_theta(i,j,k);
                } else {
                    theta_extrap(i,j,k) = prev_drho_theta(i,j,k) + beta_d *
                    ( prev_drho_theta(i,j,k) - lagged_arr(i,j,k) );
                }

                Real qv = (l_use_moisture) ? prim(i,j,k,PrimQ1_comp) : zero;
                theta_extrap(i,j,k) *= (one + RvOverRd*qv);

                lagged_arr(i,j,k) = prev_drho_theta(i,j,k);
            }
        });

        const Array4<Real>& prev_drho = Delta_rho.array(mfi);
        ParallelFor(mfi.tilebox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            prev_drho(i,j,k) = (flag_c(i,j,k).isCovered()) ? zero
                             : prev_cons(i,j,k,Rho_comp) - stage_cons(i,j,k,Rho_comp);
        });

        Box gtbz = mfi.nodaltilebox(2);
        gtbz.grow(IntVect(1,1,0));

        // EB: z-face cell flag
        const Array4<const EBCellFlag>& flag_w = (ebfact.get_w_const_factory())->getMultiEBCellFlagFab()[mfi].const_array();

        ParallelFor(gtbz, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
            // EB: set zero on covered z-faces
            if (flag_w(i,j,k).isCovered()) {
                prev_drho_w(i,j,k) = zero;
            } else {
                prev_drho_w(i,j,k) = prev_zmom(i,j,k) - stage_zmom(i,j,k);
            }
        });
    } // mfi

    // Fill the outer ghost cells of extrap from neighboring grids
    extrap.FillBoundary(geom.periodicity());

    // *************************************************************************
    // Update x- and y-momenta (EB-guarded)
    // *************************************************************************
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(S_stage_data[IntVars::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box tbx = mfi.nodaltilebox(0);
        Box tby = mfi.nodaltilebox(1);

        const Array4<Real const>& xmom_src_arr = xmom_src.const_array(mfi);
        const Array4<Real const>& ymom_src_arr = ymom_src.const_array(mfi);

        const Array4<const Real>& stage_xmom = S_stage_data[IntVars::xmom].const_array(mfi);
        const Array4<const Real>& stage_ymom = S_stage_data[IntVars::ymom].const_array(mfi);
        const Array4<const Real>& qt_arr     = qt.const_array(mfi);

        const Array4<const Real>& slow_rhs_rho_u = S_slow_rhs[IntVars::xmom].const_array(mfi);
        const Array4<const Real>& slow_rhs_rho_v = S_slow_rhs[IntVars::ymom].const_array(mfi);

        const Array4<Real>& temp_cur_xmom_arr = temp_cur_xmom.array(mfi);
        const Array4<Real>& temp_cur_ymom_arr = temp_cur_ymom.array(mfi);

        const Array4<const Real>& prev_xmom = S_prev[IntVars::xmom].const_array(mfi);
        const Array4<const Real>& prev_ymom = S_prev[IntVars::ymom].const_array(mfi);

        const Array4<Real>& avg_xmom_arr = avg_xmom.array(mfi);
        const Array4<Real>& avg_ymom_arr = avg_ymom.array(mfi);

        const Array4<const Real>& pi_stage_ca = pi_stage.const_array(mfi);
        const Array4<Real>& theta_extrap = extrap.array(mfi);

        // Map factors
        const Array4<const Real>& mf_ux = mapfac[MapFacType::u_x]->const_array(mfi);
        const Array4<const Real>& mf_vy = mapfac[MapFacType::v_y]->const_array(mfi);

        // EB
        const Array4<const EBCellFlag>& flag_c = (ebfact.get_const_factory())->getMultiEBCellFlagFab()[mfi].const_array();        
        const Array4<const EBCellFlag>& flag_u = (ebfact.get_u_const_factory())->getMultiEBCellFlagFab()[mfi].const_array();
        const Array4<const EBCellFlag>& flag_v = (ebfact.get_v_const_factory())->getMultiEBCellFlagFab()[mfi].const_array();
        const Array4<const Real> vfrac_c = (ebfact.get_const_factory())->getVolFrac().const_array(mfi);

        // *********************************************************************
        // Define updates in the RHS of {x, y, z}-momentum equations
        // *********************************************************************
        if (nrk == 0 and step == 0) {
            ParallelFor(tbx, tby,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                // EB: skip covered x-faces
                if (flag_u(i,j,k).isCovered()) {
                    temp_cur_xmom_arr(i,j,k) = stage_xmom(i,j,k);
                } else {
                    Real new_drho_u = dtau * slow_rhs_rho_u(i,j,k) + dtau * xmom_src_arr(i,j,k);
                    if ((wall_xlo && i == ilo) || (wall_xhi && i == ihi)) { new_drho_u = zero; }
                    avg_xmom_arr(i,j,k) += facinv * new_drho_u;
                    temp_cur_xmom_arr(i,j,k) = stage_xmom(i,j,k) + new_drho_u;                    
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                // EB: skip covered y-faces
                if (flag_v(i,j,k).isCovered()) {
                    temp_cur_ymom_arr(i,j,k) = stage_ymom(i,j,k);
                } else {
                    Real new_drho_v = dtau * slow_rhs_rho_v(i,j,k) + dtau * ymom_src_arr(i,j,k);
                    if ((wall_ylo && j == jlo) || (wall_yhi && j == jhi)) { new_drho_v = zero; }
                    avg_ymom_arr(i,j,k) += facinv * new_drho_v;
                    temp_cur_ymom_arr(i,j,k) = stage_ymom(i,j,k) + new_drho_v;
                }
            });
        } else {
            ParallelFor(tbx, tby,
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                // EB: skip covered x-faces
                if (flag_u(i,j,k).isCovered()) {

                    temp_cur_xmom_arr(i,j,k) = stage_xmom(i,j,k);

                } else {

                    // Gradient of Theta'' at the x-face: zero on the lateral domain faces with
                    // real-data boundaries, otherwise as in the slow step (eb_horiz_grad)
                    Real gpx = zero;
                    if (!(l_real_bc && (level == 0) && (i == ilo || i == ihi))) {
                        gpx = eb_horiz_grad(theta_extrap(i-3,j,k), theta_extrap(i-2,j,k), theta_extrap(i-1,j,k),
                                            theta_extrap(i  ,j,k), theta_extrap(i+1,j,k), theta_extrap(i+2,j,k),
                                            flag_c(i-3,j,k).isCovered(), flag_c(i-2,j,k).isCovered(),
                                            flag_c(i-1,j,k).isCovered(), flag_c(i  ,j,k).isCovered(),
                                            flag_c(i+1,j,k).isCovered(), flag_c(i+2,j,k).isCovered()) * dxi;
                    }
                    gpx *= mf_ux(i,j,0);

                    Real wt_hi = vfrac_c(i  ,j,k) / (vfrac_c(i,j,k)+vfrac_c(i-1,j,k));
                    Real wt_lo = vfrac_c(i-1,j,k) / (vfrac_c(i,j,k)+vfrac_c(i-1,j,k));

                    Real q = (l_use_moisture) ? (wt_hi * qt_arr(i,j,k) + wt_lo * qt_arr(i-1,j,k)) : zero;
                    Real pi_c = wt_lo * pi_stage_ca(i-1,j,k,0) + wt_hi * pi_stage_ca(i,j,k,0);
                    Real fast_rhs_rho_u = -Gamma * R_d * pi_c * gpx / (one + q);

                    Real new_drho_u = prev_xmom(i,j,k) - stage_xmom(i,j,k)
                                    + dtau * fast_rhs_rho_u + dtau * slow_rhs_rho_u(i,j,k)
                                    + dtau * xmom_src_arr(i,j,k);
                    if ((wall_xlo && i == ilo) || (wall_xhi && i == ihi)) { new_drho_u = zero; }

                    avg_xmom_arr(i,j,k) += facinv * new_drho_u;
                    temp_cur_xmom_arr(i,j,k) = stage_xmom(i,j,k) + new_drho_u;
                }
            },
            [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                // EB: skip covered y-faces
                if (flag_v(i,j,k).isCovered()) {

                    temp_cur_ymom_arr(i,j,k) = stage_ymom(i,j,k);

                } else {

                    // Gradient of Theta'' at the y-face, as for the x-face
                    Real gpy = zero;
                    if (!(l_real_bc && (level == 0) && (j == jlo || j == jhi))) {
                        gpy = eb_horiz_grad(theta_extrap(i,j-3,k), theta_extrap(i,j-2,k), theta_extrap(i,j-1,k),
                                            theta_extrap(i,j  ,k), theta_extrap(i,j+1,k), theta_extrap(i,j+2,k),
                                            flag_c(i,j-3,k).isCovered(), flag_c(i,j-2,k).isCovered(),
                                            flag_c(i,j-1,k).isCovered(), flag_c(i,j  ,k).isCovered(),
                                            flag_c(i,j+1,k).isCovered(), flag_c(i,j+2,k).isCovered()) * dyi;
                    }
                    gpy *= mf_vy(i,j,0);

                    Real wt_hi = vfrac_c(i  ,j,k) / (vfrac_c(i,j,k) + vfrac_c(i,j-1,k));
                    Real wt_lo = vfrac_c(i,j-1,k) / (vfrac_c(i,j,k) + vfrac_c(i,j-1,k));

                    Real q = (l_use_moisture) ? (wt_hi * qt_arr(i,j,k) + wt_lo * qt_arr(i,j-1,k)) : zero;
                    Real pi_c = wt_lo * pi_stage_ca(i,j-1,k,0) + wt_hi * pi_stage_ca(i,j,k,0);
                    Real fast_rhs_rho_v = -Gamma * R_d * pi_c * gpy / (one + q);

                    Real new_drho_v = prev_ymom(i,j,k) - stage_ymom(i,j,k)
                                    + dtau * fast_rhs_rho_v + dtau * slow_rhs_rho_v(i,j,k)
                                    + dtau * ymom_src_arr(i,j,k);
                    if ((wall_ylo && j == jlo) || (wall_yhi && j == jhi)) { new_drho_v = zero; }

                    avg_ymom_arr(i,j,k) += facinv * new_drho_v;
                    temp_cur_ymom_arr(i,j,k) = stage_ymom(i,j,k) + new_drho_v;
                }
            });
        } // nrk > 0 and/or step > 0

        // On the coarse/fine faces of a fine level, the coarse level's flux over this substep
        // (CFFaceFluxes) in place of the level's own; covered faces are left unchanged
        const Array4<const Real>& mf_uy = mapfac[MapFacType::u_y]->const_array(mfi);
        const Array4<const Real>& mf_vx = mapfac[MapFacType::v_x]->const_array(mfi);
        for (int dir = 0; dir < 2; ++dir) {
            if (!cf_fluxes.tgt[dir]) { continue; }
            const Box& fbx = (dir == 0) ? tbx : tby;
            const Array4<const Real>& tgt = cf_fluxes.tgt[dir]->const_array(mfi);
            const Array4<Real>& cur = (dir == 0) ? temp_cur_xmom_arr : temp_cur_ymom_arr;
            const Array4<Real>& avg = (dir == 0) ? avg_xmom_arr      : avg_ymom_arr;
            const Array4<const Real>& mf = (dir == 0) ? mf_uy : mf_vx;
            const Array4<const EBCellFlag>& flag_f = (dir == 0) ? flag_u : flag_v;
            ParallelFor(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (flag_f(i,j,k).isCovered()) { return; }
                // The floor keeps the division valid where an optimized CPU build evaluates the
                // branch on faces that do not take it (as in erf_substep_NS)
                const Real m = amrex::max(mf(i,j,0), std::numeric_limits<Real>::min());
                if (tgt(i,j,k,1) > myhalf) {
                    Real new_mom = tgt(i,j,k,0) * m;
                    avg(i,j,k) += facinv * (new_mom - cur(i,j,k));
                    cur(i,j,k)  = new_mom;
                }
            });
        }

        // On a coarse level, the flux each face applied over this substep
        for (int dir = 0; dir < 2; ++dir) {
            if (!cf_fluxes.rec[dir]) { continue; }
            const Box& fbx = (dir == 0) ? tbx : tby;
            const Array4<Real>& rec = cf_fluxes.rec[dir]->array(mfi);
            const Array4<const Real>& cur = (dir == 0) ? temp_cur_xmom_arr : temp_cur_ymom_arr;
            const Array4<const Real>& mf  = (dir == 0) ? mf_uy : mf_vx;
            ParallelFor(fbx, [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                rec(i,j,k) = cur(i,j,k) / mf(i,j,0);
            });
        }
    } //mfi

    // *************************************************************************
    // Horizontal flux divergence R^xy of rho'' and Theta'' (cut-cell form), and its
    // state redistribution
    //
    //   Rtilde^xy = - ( SRD( phi'' - dtau R^xy ) - phi'' ) / dtau,   phi'' = phi^prev - phi^t
    //
    // so that phi'' - dtau Rtilde^xy is the redistributed state. It is computed for all grids
    // before the solve, since SRD couples a small cell to its neighbors across tiles.
    // *************************************************************************
    {
    BL_PROFILE("substep_EB_Rxy_srd");

    // -R^xy (the rate redistributed) and the reference state, with the ghost cells SRD reads
    const int ng_srd = 3;
    MultiFab neg_Rxy (ba, dm, 2, ng_srd);
    MultiFab pert_ref(ba, dm, 2, ng_srd);
    neg_Rxy.setVal(zero);

#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(S_stage_data[IntVars::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        Box bx = mfi.tilebox();

        const Array4<const Real>& stage_xmom = S_stage_data[IntVars::xmom].const_array(mfi);
        const Array4<const Real>& stage_ymom = S_stage_data[IntVars::ymom].const_array(mfi);
        const Array4<const Real>& prim       = S_stage_prim.const_array(mfi);
        const Array4<const Real>& prev_cons  = S_prev[IntVars::cons].const_array(mfi);
        const Array4<const Real>& stage_cons = S_stage_data[IntVars::cons].const_array(mfi);

        const Array4<const Real>& temp_cur_xmom_arr = temp_cur_xmom.const_array(mfi);
        const Array4<const Real>& temp_cur_ymom_arr = temp_cur_ymom.const_array(mfi);

        const Array4<const Real>& mf_mx = mapfac[MapFacType::m_x]->const_array(mfi);
        const Array4<const Real>& mf_my = mapfac[MapFacType::m_y]->const_array(mfi);
        const Array4<const Real>& mf_uy = mapfac[MapFacType::u_y]->const_array(mfi);
        const Array4<const Real>& mf_vx = mapfac[MapFacType::v_x]->const_array(mfi);

        EBCellFlagFab const& flag_c_fab = (ebfact.get_const_factory())->getMultiEBCellFlagFab()[mfi];
        bool l_singlevalued = (flag_c_fab.getType(bx) == FabType::singlevalued);
        const Array4<const EBCellFlag> flag_c = flag_c_fab.const_array();
        const Array4<const Real> apx_c = l_singlevalued ? (ebfact.get_const_factory())->getAreaFrac()[0]->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real> apy_c = l_singlevalued ? (ebfact.get_const_factory())->getAreaFrac()[1]->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real> vfrac_c = (ebfact.get_const_factory())->getVolFrac().const_array(mfi);

        const Array4<Real>& mRxy = neg_Rxy.array(mfi);
        const Array4<Real>& ref  = pert_ref.array(mfi);

        // Reference state phi'' at the start of the substep; the ghost cells inside the domain
        // are replaced by FillBoundary below
        ParallelFor(mfi.growntilebox(ng_srd), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (flag_c(i,j,k).isCovered()) {
                ref(i,j,k,Rho_comp)      = zero;
                ref(i,j,k,RhoTheta_comp) = zero;
            } else {
                ref(i,j,k,Rho_comp)      = prev_cons(i,j,k,Rho_comp)      - stage_cons(i,j,k,Rho_comp);
                ref(i,j,k,RhoTheta_comp) = prev_cons(i,j,k,RhoTheta_comp) - stage_cons(i,j,k,RhoTheta_comp);
            }
        });

        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (flag_c(i,j,k).isCovered()) { return; }

            Real xflux_lo = (temp_cur_xmom_arr(i  ,j,k) - stage_xmom(i  ,j,k)) / mf_uy(i  ,j,0);
            Real xflux_hi = (temp_cur_xmom_arr(i+1,j,k) - stage_xmom(i+1,j,k)) / mf_uy(i+1,j,0);
            Real yflux_lo = (temp_cur_ymom_arr(i,j  ,k) - stage_ymom(i,j  ,k)) / mf_vx(i,j  ,0);
            Real yflux_hi = (temp_cur_ymom_arr(i,j+1,k) - stage_ymom(i,j+1,k)) / mf_vx(i,j+1,0);

            Real mfsq = mf_mx(i,j,0) * mf_my(i,j,0);

            Real apx_hi = l_singlevalued ? apx_c(i+1,j,k) : one;
            Real apx_lo = l_singlevalued ? apx_c(i  ,j,k) : one;
            Real apy_hi = l_singlevalued ? apy_c(i,j+1,k) : one;
            Real apy_lo = l_singlevalued ? apy_c(i,j  ,k) : one;

            Real theta_t_x_hi = eb_face_avg(prim(i,j,k,0), prim(i+1,j,k,0), vfrac_c(i,j,k), vfrac_c(i+1,j,k));
            Real theta_t_x_lo = eb_face_avg(prim(i,j,k,0), prim(i-1,j,k,0), vfrac_c(i,j,k), vfrac_c(i-1,j,k));
            Real theta_t_y_hi = eb_face_avg(prim(i,j,k,0), prim(i,j+1,k,0), vfrac_c(i,j,k), vfrac_c(i,j+1,k));
            Real theta_t_y_lo = eb_face_avg(prim(i,j,k,0), prim(i,j-1,k,0), vfrac_c(i,j,k), vfrac_c(i,j-1,k));

            Real Rxy_rho = ( ( apx_hi * xflux_hi - apx_lo * xflux_lo ) * dxi * mfsq
                           + ( apy_hi * yflux_hi - apy_lo * yflux_lo ) * dyi * mfsq ) / vfrac_c(i,j,k);
            Real Rxy_th  = ( ( apx_hi * xflux_hi * theta_t_x_hi - apx_lo * xflux_lo * theta_t_x_lo ) * dxi * mfsq
                           + ( apy_hi * yflux_hi * theta_t_y_hi - apy_lo * yflux_lo * theta_t_y_lo ) * dyi * mfsq ) / vfrac_c(i,j,k);

            mRxy(i,j,k,Rho_comp)      = -Rxy_rho;
            mRxy(i,j,k,RhoTheta_comp) = -Rxy_th;
        });
    } // mfi

    pert_ref.FillBoundary(geom.periodicity());

    // temp_rhs := S_dtau[phi'', -R^xy] (redistribute_term fills the ghost cells of neg_Rxy, and
    // copies the rate unchanged in grids without cut cells)
    redistribute_term(2, geom, temp_rhs, neg_Rxy, pert_ref, *(ebfact.get_const_factory()), bcrec_d, dtau);

    // Rtilde^xy = - S_dtau[phi'', -R^xy]; zero in covered cells, where SRD leaves a large value
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(temp_rhs,TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Array4<const EBCellFlag> flag_c = (ebfact.get_const_factory())->getMultiEBCellFlagFab()[mfi].const_array();
        const Array4<Real>& rhs = temp_rhs.array(mfi);
        ParallelFor(mfi.tilebox(), 2, [=] AMREX_GPU_DEVICE (int i, int j, int k, int n) noexcept
        {
            rhs(i,j,k,n) = (flag_c(i,j,k).isCovered()) ? zero : -rhs(i,j,k,n);
        });
    }
    }

    // *************************************************************************
    // Main loop: vertical flux / tridiagonal solve / cons update
    // *************************************************************************
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    {
    std::array<FArrayBox,AMREX_SPACEDIM> flux;
    for ( MFIter mfi(S_stage_data[IntVars::cons],TileNoZ()); mfi.isValid(); ++mfi)
    {
        Box bx  = mfi.tilebox();
        Box tbz = surroundingNodes(bx,2);

        Box vbx = mfi.validbox();
        const auto& vbx_hi = ubound(vbx);

        const Array4<Real const>& zmom_src_arr = zmom_src.const_array(mfi);

        const Array4<const Real>& stage_xmom = S_stage_data[IntVars::xmom].const_array(mfi);
        const Array4<const Real>& stage_ymom = S_stage_data[IntVars::ymom].const_array(mfi);
        const Array4<const Real>& stage_zmom = S_stage_data[IntVars::zmom].const_array(mfi);
        const Array4<const Real>& prim        = S_stage_prim.const_array(mfi);

        const Array4<const Real>& prev_drho_theta = Delta_rho_theta.array(mfi);

        const Array4<const Real>& prev_cons  = S_prev[IntVars::cons].const_array(mfi);
        const Array4<const Real>& stage_cons = S_stage_data[IntVars::cons].const_array(mfi);

        const Array4<const Real>& slow_rhs_cons  = S_slow_rhs[IntVars::cons].const_array(mfi);
        const Array4<const Real>& slow_rhs_rho_w = S_slow_rhs[IntVars::zmom].const_array(mfi);

        const Array4<const Real>& prev_zmom = S_prev[IntVars::zmom].const_array(mfi);
        const Array4<      Real>&  cur_zmom = S_data[IntVars::zmom].array(mfi);

        const Array4<Real>& temp_cur_xmom_arr = temp_cur_xmom.array(mfi);
        const Array4<Real>& temp_cur_ymom_arr = temp_cur_ymom.array(mfi);

        const Array4<Real>& avg_zmom_arr = avg_zmom.array(mfi);

        // Map factors
        const Array4<const Real>& mf_mx = mapfac[MapFacType::m_x]->const_array(mfi);
        const Array4<const Real>& mf_my = mapfac[MapFacType::m_y]->const_array(mfi);
        const Array4<const Real>& mf_uy = mapfac[MapFacType::u_y]->const_array(mfi);
        const Array4<const Real>& mf_vx = mapfac[MapFacType::v_x]->const_array(mfi);

        // EB cell flags
        EBCellFlagFab const& flag_c_fab = (ebfact.get_const_factory())->getMultiEBCellFlagFab()[mfi];
        bool l_singlevalued = (flag_c_fab.getType(bx) == FabType::singlevalued);
        const Array4<const EBCellFlag> flag_c = flag_c_fab.const_array();
        const Array4<const Real> apz_c = l_singlevalued ? (ebfact.get_const_factory())->getAreaFrac()[2]->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real> vfrac_c = (ebfact.get_const_factory())->getVolFrac().const_array(mfi);
        const Array4<const EBCellFlag>& flag_w = (ebfact.get_w_const_factory())->getMultiEBCellFlagFab()[mfi].const_array();

        // Per-column first uncovered w-face index (terrain-only EB)
        const Array4<const int> k_terr = ebfact.get_k_terrain().const_array(mfi);

        FArrayBox RHS_fab;  RHS_fab.resize(tbz, 1, The_Async_Arena());
        FArrayBox soln_fab; soln_fab.resize(tbz, 1, The_Async_Arena());
        soln_fab.setVal<RunOn::Device>(zero);

        auto const& RHS_a  = RHS_fab.array();
        auto const& soln_a = soln_fab.array();

        auto const& temp_rhs_arr = temp_rhs.array(mfi);

        auto const&     coeffA_a =     coeff_A_mf.array(mfi);
        auto const& inv_coeffB_a = inv_coeff_B_mf.array(mfi);
        auto const&     coeffC_a =     coeff_C_mf.array(mfi);
        auto const&     coeffP_a =     coeff_P_mf.array(mfi);
        auto const&     coeffQ_a =     coeff_Q_mf.array(mfi);

        for (int dir = 0; dir < AMREX_SPACEDIM; ++dir) {
            flux[dir].resize(surroundingNodes(bx,dir),2,The_Async_Arena());
            flux[dir].setVal<RunOn::Device>(0);
        }
        const GpuArray<const Array4<Real>, AMREX_SPACEDIM>
            flx_arr{{AMREX_D_DECL(flux[0].array(), flux[1].array(), flux[2].array())}};

        // x- and y- fluxes of rho and (rho theta) for the flux registers (temp_rhs already holds
        // the redistributed R^xy, computed from the same fluxes above)
        if (l_reflux) {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                if (flag_c(i,j,k).isCovered()) { return; }

                Real xflux_lo = (temp_cur_xmom_arr(i  ,j,k) - stage_xmom(i  ,j,k)) / mf_uy(i  ,j,0);
                Real xflux_hi = (temp_cur_xmom_arr(i+1,j,k) - stage_xmom(i+1,j,k)) / mf_uy(i+1,j,0);
                Real yflux_lo = (temp_cur_ymom_arr(i,j  ,k) - stage_ymom(i,j  ,k)) / mf_vx(i,j  ,0);
                Real yflux_hi = (temp_cur_ymom_arr(i,j+1,k) - stage_ymom(i,j+1,k)) / mf_vx(i,j+1,0);

                Real theta_t_x_hi = eb_face_avg(prim(i,j,k,0), prim(i+1,j,k,0), vfrac_c(i,j,k), vfrac_c(i+1,j,k));
                Real theta_t_x_lo = eb_face_avg(prim(i,j,k,0), prim(i-1,j,k,0), vfrac_c(i,j,k), vfrac_c(i-1,j,k));
                Real theta_t_y_hi = eb_face_avg(prim(i,j,k,0), prim(i,j+1,k,0), vfrac_c(i,j,k), vfrac_c(i,j+1,k));
                Real theta_t_y_lo = eb_face_avg(prim(i,j,k,0), prim(i,j-1,k,0), vfrac_c(i,j,k), vfrac_c(i,j-1,k));

                (flx_arr[0])(i,j,k,0) = xflux_lo;
                (flx_arr[0])(i,j,k,1) = xflux_lo * theta_t_x_lo;
                (flx_arr[1])(i,j,k,0) = yflux_lo;
                (flx_arr[1])(i,j,k,1) = yflux_lo * theta_t_y_lo;
                if (i == vbx_hi.x) {
                    (flx_arr[0])(i+1,j,k,0) = xflux_hi;
                    (flx_arr[0])(i+1,j,k,1) = xflux_hi * theta_t_x_hi;
                }
                if (j == vbx_hi.y) {
                    (flx_arr[1])(i,j+1,k,0) = yflux_hi;
                    (flx_arr[1])(i,j+1,k,1) = yflux_hi * theta_t_y_hi;
                }
            });
        }

        Box bx_shrunk_in_k = bx;
        int klo = tbz.smallEnd(2);
        int khi = tbz.bigEnd(2);
        bx_shrunk_in_k.setSmall(2,klo+1);
        bx_shrunk_in_k.setBig(2,khi-1);

        // *********************************************************************
        // RHS of the vertical tridiagonal system on the interior faces
        //
        // Only faces with an open cell on both sides are solved for.  All other faces are
        // identity rows in make_fast_coeffs_EB (A = C = 0, B = 1) and get RHS = 0:
        //   - covered z-faces;
        //   - the bottom face of a column (cell k-1 covered), whose W'' is set explicitly below.
        // *********************************************************************
        ParallelFor(bx_shrunk_in_k, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            RHS_a(i,j,k) = zero;

            if (flag_w(i,j,k).isCovered() || flag_c(i,j,k).isCovered() || flag_c(i,j,k-1).isCovered()) {
                return;
            }

            Real coeff_P = coeffP_a(i,j,k);
            Real coeff_Q = coeffQ_a(i,j,k);

            // Face weight of the cell above (k); 1-lam is that of the cell below (k-1)
            Real lam = vfrac_c(i,j,k) / (vfrac_c(i,j,k) + vfrac_c(i,j,k-1));

            // Volume-weighted theta^t on faces k-1, k, k+1
            Real theta_t_lo  = eb_face_avg(prim(i,j,k-2,PrimTheta_comp), prim(i,j,k-1,PrimTheta_comp),
                                           vfrac_c(i,j,k-2), vfrac_c(i,j,k-1));
            Real theta_t_mid = (one-lam) * prim(i,j,k-1,PrimTheta_comp) + lam * prim(i,j,k,PrimTheta_comp);
            Real theta_t_hi  = eb_face_avg(prim(i,j,k  ,PrimTheta_comp), prim(i,j,k+1,PrimTheta_comp),
                                           vfrac_c(i,j,k  ), vfrac_c(i,j,k+1));

            Real Omega_kp1 = prev_zmom(i,j,k+1) - stage_zmom(i,j,k+1);
            Real Omega_k   = prev_zmom(i,j,k  ) - stage_zmom(i,j,k  );
            Real Omega_km1 = prev_zmom(i,j,k-1) - stage_zmom(i,j,k-1);

            Real old_drho_k   = prev_cons(i,j,k  ,Rho_comp) - stage_cons(i,j,k  ,Rho_comp);
            Real old_drho_km1 = prev_cons(i,j,k-1,Rho_comp) - stage_cons(i,j,k-1,Rho_comp);

            Real apz_km1 = l_singlevalued ? apz_c(i,j,k-1) : one;
            Real apz_k   = l_singlevalued ? apz_c(i,j,k  ) : one;
            Real apz_kp1 = l_singlevalued ? apz_c(i,j,k+1) : one;

            // Cut-cell divergence of the explicit vertical fluxes W''^tau and W''^tau thetahat^t
            // in cells k and k-1
            Real divW_k     = dzi / vfrac_c(i,j,k  ) * ( apz_kp1 * Omega_kp1 - apz_k   * Omega_k   );
            Real divW_km1   = dzi / vfrac_c(i,j,k-1) * ( apz_k   * Omega_k   - apz_km1 * Omega_km1 );
            Real divWth_k   = dzi / vfrac_c(i,j,k  ) * ( apz_kp1 * Omega_kp1 * theta_t_hi
                                                       - apz_k   * Omega_k   * theta_t_mid );
            Real divWth_km1 = dzi / vfrac_c(i,j,k-1) * ( apz_k   * Omega_k   * theta_t_mid
                                                       - apz_km1 * Omega_km1 * theta_t_lo  );

            // R^(0)
            Real R0_tmp = coeff_P * prev_drho_theta(i,j,k) + coeff_Q * prev_drho_theta(i,j,k-1)
                        - gravity * ( lam * old_drho_k + (one-lam) * old_drho_km1 );

            // R^(1) (temp_rhs holds the redistributed R^xy here)
            Real R1_tmp =       lam  * gravity * ( temp_rhs_arr(i,j,k  ,Rho_comp) + beta_1 * divW_k
                                                 - slow_rhs_cons(i,j,k  ,Rho_comp) )
                        + (one-lam)  * gravity * ( temp_rhs_arr(i,j,k-1,Rho_comp) + beta_1 * divW_km1
                                                 - slow_rhs_cons(i,j,k-1,Rho_comp) )
                        + coeff_P * ( slow_rhs_cons(i,j,k  ,RhoTheta_comp) - temp_rhs_arr(i,j,k  ,RhoTheta_comp)
                                    - beta_1 * divWth_k )
                        + coeff_Q * ( slow_rhs_cons(i,j,k-1,RhoTheta_comp) - temp_rhs_arr(i,j,k-1,RhoTheta_comp)
                                    - beta_1 * divWth_km1 );

            RHS_a(i,j,k) = Omega_k + dtau * (slow_rhs_rho_w(i,j,k) + R0_tmp + dtau * beta_2 * R1_tmp + zmom_src_arr(i,j,k));
        }); // bx_shrunk_in_k

        Box b2d = tbz;
        b2d.setRange(2,0);

        auto const lo = lbound(bx);
        auto const hi = ubound(bx);

        // Bottom and top faces of the box, as in erf_substep_NS: on a box face inside the domain,
        // w = w_old + dtau * slow_rhs; at the domain bottom and top the row is zero (W'' = 0 at the
        // ground and at a wall, W''_top = W''_top-1 for outflow, as set in make_fast_coeffs_EB)
        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            RHS_a(i,j,lo.z) = (lo.z == domlo.z || flag_w(i,j,lo.z).isCovered())
                            ? zero
                            : prev_zmom(i,j,lo.z) - stage_zmom(i,j,lo.z)
                            + dtau * slow_rhs_rho_w(i,j,lo.z)
                            + dtau * zmom_src_arr(i,j,lo.z);

            RHS_a(i,j,hi.z+1) = (hi.z == domhi.z || flag_w(i,j,hi.z+1).isCovered())
                              ? zero
                              : prev_zmom(i,j,hi.z+1) - stage_zmom(i,j,hi.z+1)
                              + dtau * slow_rhs_rho_w(i,j,hi.z+1)
                              + dtau * zmom_src_arr(i,j,hi.z+1);
        }); // b2d

        // (rho w) on the coarse/fine faces of a fine level at the end of this substep, from the
        // coarse level (open faces only)
        if (cf_fluxes.tgt_w) {
            const Array4<const Real>& tgt   = cf_fluxes.tgt[2]->const_array(mfi);
            const Array4<const Real>& tgt_w = cf_fluxes.tgt_w->const_array(mfi);
            ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
            {
                if (tgt(i,j,lo.z,1) > myhalf && !flag_w(i,j,lo.z).isCovered()) {
                    RHS_a(i,j,lo.z) = tgt_w(i,j,lo.z) - stage_zmom(i,j,lo.z);
                }
                if (tgt(i,j,hi.z+1,1) > myhalf && !flag_w(i,j,hi.z+1).isCovered()) {
                    RHS_a(i,j,hi.z+1) = tgt_w(i,j,hi.z+1) - stage_zmom(i,j,hi.z+1);
                }
            });
        }

        // *********************************************************************
        // Tridiagonal solve for W'' -- variable-length columns (terrain-only EB)
        //
        // Each column starts from its first uncovered w-face, k_terr(i,j,0), clamped to this box.
        // The rows below it are identity rows with RHS = 0, so soln (zero-initialized) is zero
        // there and starting lower (the tile-wide minimum on the CPU) gives the same result.
        // inv_coeffB holds the inverse of the pivots of the LU factorization.
        // *********************************************************************
#ifdef AMREX_USE_GPU
        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            int k_start = amrex::max(k_terr(i,j,0), lo.z);

            // Fully covered column -- soln is already zero
            if (k_start > hi.z+1) { return; }

            soln_a(i,j,k_start) = RHS_a(i,j,k_start) * inv_coeffB_a(i,j,k_start);
            for (int k = k_start+1; k <= hi.z+1; k++) {
                soln_a(i,j,k) = (RHS_a(i,j,k) - coeffA_a(i,j,k)*soln_a(i,j,k-1)) * inv_coeffB_a(i,j,k);
            }
            for (int k = hi.z; k >= k_start; k--) {
                soln_a(i,j,k) -= (coeffC_a(i,j,k) * inv_coeffB_a(i,j,k)) * soln_a(i,j,k+1);
            }
        }); // b2d
#else
        int k_min = hi.z + 2; // sentinel
        for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                k_min = std::min(k_min, std::max(k_terr(i,j,0), lo.z));
            }
        }
        if (k_min <= hi.z+1) {
            for (int j = lo.y; j <= hi.y; ++j) {
                AMREX_PRAGMA_SIMD
                for (int i = lo.x; i <= hi.x; ++i) {
                    soln_a(i,j,k_min) = RHS_a(i,j,k_min) * inv_coeffB_a(i,j,k_min);
                }
            }
            for (int k = k_min+1; k <= hi.z+1; ++k) {
                for (int j = lo.y; j <= hi.y; ++j) {
                    AMREX_PRAGMA_SIMD
                    for (int i = lo.x; i <= hi.x; ++i) {
                        soln_a(i,j,k) = (RHS_a(i,j,k) - coeffA_a(i,j,k)*soln_a(i,j,k-1)) * inv_coeffB_a(i,j,k);
                    }
                }
            }
            for (int k = hi.z; k >= k_min; --k) {
                for (int j = lo.y; j <= hi.y; ++j) {
                    AMREX_PRAGMA_SIMD
                    for (int i = lo.x; i <= hi.x; ++i) {
                        soln_a(i,j,k) -= (coeffC_a(i,j,k) * inv_coeffB_a(i,j,k)) * soln_a(i,j,k+1);
                    }
                }
            }
        } // k_min <= hi.z+1
#endif

        // (rho w) at the end of the substep on the open faces (covered faces keep their value).
        // A coarse/fine face whose (rho w) is imposed from the coarse level is not damped: the
        // coarse level has damped it already, and it must match the record
        const bool has_tgt_w = (cf_fluxes.tgt_w != nullptr);
        const Array4<const Real> tgt_flag = (has_tgt_w) ? cf_fluxes.tgt[2]->const_array(mfi) : Array4<const Real>{};
        ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            if (!flag_w(i,j,k).isCovered()) {
                cur_zmom(i,j,k) = stage_zmom(i,j,k) + soln_a(i,j,k);
                const bool imposed = has_tgt_w && (tgt_flag(i,j,k,1) > myhalf);
                // Every face but the ground, as in erf_substep_NS
                if (l_rayleigh_impl_for_w && k > domlo.z && !imposed) {
                    cur_zmom(i,j,k) /= (one + l_damp_coef * dtau * sinesq_stag_d[k]);
                }
            }
        });

        // *********************************************************************
        // Update rho'' and Theta'' with the cut-cell vertical flux divergence
        //
        //   (a^z_{k+1} F_{k+1} - a^z_k F_k) / (alpha_k dz),  F = W''^{tau+beta} (thetahat^t)
        //
        // with the same volume-weighted thetahat^t as the tridiagonal system
        // *********************************************************************
        const Array4<Real>& prev_drho_w = Delta_rho_w.array(mfi);
        const bool has_tgt_z = (cf_fluxes.tgt[2] != nullptr);
        const bool has_rec_z = (cf_fluxes.rec[2] != nullptr);
        const Array4<const Real> tgt_z = (has_tgt_z) ? cf_fluxes.tgt[2]->const_array(mfi) : Array4<const Real>{};
        const Array4<      Real> rec_z = (has_rec_z) ? cf_fluxes.rec[2]->array(mfi)       : Array4<Real>{};
        ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (flag_c(i,j,k).isCovered()) { return; }

            Real zflux_lo = beta_2 * soln_a(i,j,k  ) + beta_1 * prev_drho_w(i,j,k  );
            Real zflux_hi = beta_2 * soln_a(i,j,k+1) + beta_1 * prev_drho_w(i,j,k+1);

            // On the coarse/fine faces of a fine level, the coarse level's flux over this substep
            if (has_tgt_z) {
                Real mfsq_t = mf_mx(i,j,0) * mf_my(i,j,0);
                if (tgt_z(i,j,k  ,1) > myhalf) { zflux_lo = tgt_z(i,j,k  ,0) * mfsq_t - stage_zmom(i,j,k  ); }
                if (tgt_z(i,j,k+1,1) > myhalf) { zflux_hi = tgt_z(i,j,k+1,0) * mfsq_t - stage_zmom(i,j,k+1); }
            }

            // On a coarse level, the flux each face applied over this substep
            if (has_rec_z) {
                Real mfsq_r = mf_mx(i,j,0) * mf_my(i,j,0);
                rec_z(i,j,k) = (zflux_lo + stage_zmom(i,j,k)) / mfsq_r;
                if (k == vbx_hi.z) {
                    rec_z(i,j,k+1) = (zflux_hi + stage_zmom(i,j,k+1)) / mfsq_r;
                }
            }

            Real theta_t_lo = eb_face_avg(prim(i,j,k-1,PrimTheta_comp), prim(i,j,k  ,PrimTheta_comp),
                                          vfrac_c(i,j,k-1), vfrac_c(i,j,k  ));
            Real theta_t_hi = eb_face_avg(prim(i,j,k  ,PrimTheta_comp), prim(i,j,k+1,PrimTheta_comp),
                                          vfrac_c(i,j,k  ), vfrac_c(i,j,k+1));

            Real mfsq = mf_mx(i,j,0) * mf_my(i,j,0);

            avg_zmom_arr(i,j,k) += facinv * zflux_lo / mfsq;
            if (l_reflux) {
                (flx_arr[2])(i,j,k,0) = zflux_lo / mfsq;
                (flx_arr[2])(i,j,k,1) = (flx_arr[2])(i,j,k,0) * theta_t_lo;
            }

            if (k == vbx_hi.z) {
                avg_zmom_arr(i,j,k+1) += facinv * zflux_hi / mfsq;
                if (l_reflux) {
                    (flx_arr[2])(i,j,k+1,0) = zflux_hi / mfsq;
                    (flx_arr[2])(i,j,k+1,1) = (flx_arr[2])(i,j,k+1,0) * theta_t_hi;
                }
            }

            Real apz_k   = l_singlevalued ? apz_c(i,j,k  ) : one;
            Real apz_kp1 = l_singlevalued ? apz_c(i,j,k+1) : one;

            Real fac = dzi / vfrac_c(i,j,k);
            temp_rhs_arr(i,j,k,Rho_comp     ) += fac * ( apz_kp1 * zflux_hi              - apz_k * zflux_lo              );
            temp_rhs_arr(i,j,k,RhoTheta_comp) += fac * ( apz_kp1 * zflux_hi * theta_t_hi - apz_k * zflux_lo * theta_t_lo );
        });

        // *********************************************************************
        // Bottom face of a column whose cell below is covered.
        // The face has zero area, so its W'' enters no other row, and it is evaluated explicitly
        // from Theta'' and rho'' at tau + beta, with Theta''_{k-1} := 2 Theta''_k - Theta''_{k+1}
        // and lambda_k = 1:
        //
        //   W''^{tau+dtau}_k = W''^tau_k + dtau ( O_k Theta''_{k+1} + P_k Theta''_k - g rho''_k + R^{t,W}_k ),
        //   O_k = -gamma R_d pi_k / dz,  P_k = gamma R_d pi_k / dz + N_k
        //
        // make_fast_coeffs_EB stores gamma R_d pi_k / dz in P and N_k in Q for this face.
        // With erf.eb_cover_zero_area_faces = true this face is covered and nothing is done here.
        // *********************************************************************
        {
        const Array4<const Real>& cc_src_arr = cc_src.const_array(mfi);
        const Array4<const Real>& prev_drho  = Delta_rho.const_array(mfi);

        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int)
        {
            // On the bottom face of the box (k = lo.z) the box-face condition above applies instead
            const int k = k_terr(i,j,0);
            if (k <= lo.z || k > hi.z) { return; }
            if (flag_w(i,j,k).isCovered() || flag_c(i,j,k).isCovered() || !flag_c(i,j,k-1).isCovered()) {
                return;
            }

            // Theta'' and rho'' at tau + beta in cell kk, from the update above
            auto theta_b = [=] (int kk) -> Real {
                Real th_new = prev_drho_theta(i,j,kk) + dtau * ( slow_rhs_cons(i,j,kk,RhoTheta_comp)
                                                               - temp_rhs_arr (i,j,kk,RhoTheta_comp)
                                                               + cc_src_arr   (i,j,kk,RhoTheta_comp) );
                return beta_1 * prev_drho_theta(i,j,kk) + beta_2 * th_new;
            };
            Real rho_new = prev_drho(i,j,k) + dtau * ( slow_rhs_cons(i,j,k,Rho_comp)
                                                     - temp_rhs_arr (i,j,k,Rho_comp)
                                                     + cc_src_arr   (i,j,k,Rho_comp) );
            Real rho_b   = beta_1 * prev_drho(i,j,k) + beta_2 * rho_new;

            Real qv_0 = (l_use_moisture) ? prim(i,j,k,PrimQ1_comp) : zero;
            Real thm_0 = theta_b(k) * (one + RvOverRd*qv_0);

            // Cell k+1 is not available at the top of the box or if covered: zero gradient
            const bool use_kp1 = (k+1 <= hi.z) && !flag_c(i,j,k+1).isCovered();
            Real thm_1 = thm_0;
            if (use_kp1) {
                Real qv_1 = (l_use_moisture) ? prim(i,j,k+1,PrimQ1_comp) : zero;
                thm_1 = theta_b(k+1) * (one + RvOverRd*qv_1);
            }

            // As in the interior rows, the (1+q) normalization is in P and Q only
            Real coeff_G = coeffP_a(i,j,k); // gamma R_d pi_k / dz / (1+q)
            Real coeff_N = coeffQ_a(i,j,k); // N_k / (1+q)

            Real fast_rhs_rho_w = - coeff_G * ( thm_1 - thm_0 )
                                  + coeff_N * theta_b(k)
                                  - gravity * rho_b;

            Real new_drho_w = prev_drho_w(i,j,k)
                            + dtau * ( fast_rhs_rho_w + slow_rhs_rho_w(i,j,k) + zmom_src_arr(i,j,k) );

            // The flux loop above used soln_a(i,j,k) = 0 for this face; its area is zero, so only
            // the time-averaged momentum needs the correction
            Real mfsq = mf_mx(i,j,0) * mf_my(i,j,0);
            avg_zmom_arr(i,j,k) += facinv * beta_2 * ( new_drho_w - soln_a(i,j,k) ) / mfsq;

            cur_zmom(i,j,k) = stage_zmom(i,j,k) + new_drho_w;
            if (l_rayleigh_impl_for_w) {
                cur_zmom(i,j,k) /= (one + l_damp_coef * dtau * sinesq_stag_d[k]);
            }
        }); // b2d
        }

        if (l_reflux) {
            int strt_comp_reflux = 0;
            // rho and (rho theta), as in erf_substep_NS; with EB only (rho theta) is refluxed, since the
            // coarse/fine faces of a fine level carry the coarse mass flux (see ERF::synchronize_with_finer)
            int  num_comp_reflux = 2;
            if (level < finest_level) {
                fr_as_crse->CrseAdd(mfi,
                    {{AMREX_D_DECL(&(flux[0]), &(flux[1]), &(flux[2]))}},
                    dx, dtau, strt_comp_reflux, strt_comp_reflux, num_comp_reflux, RunOn::Device);
            }
            if (level > 0) {
                fr_as_fine->FineAdd(mfi,
                    {{AMREX_D_DECL(&(flux[0]), &(flux[1]), &(flux[2]))}},
                    dx, dtau, strt_comp_reflux, strt_comp_reflux, num_comp_reflux, RunOn::Device);
            }
            Gpu::streamSynchronize();
        } // two-way coupling
    } // mfi
    } // OMP

    // *************************************************************************
    // Final: update cons (rho, rho_theta) — EB-guarded
    // *************************************************************************
#ifdef _OPENMP
#pragma omp parallel if (Gpu::notInLaunchRegion())
#endif
    for ( MFIter mfi(S_stage_data[IntVars::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
    {
        const Box& bx = mfi.tilebox();

        const Array4<Real>&       cur_cons  = S_data[IntVars::cons].array(mfi);
        const Array4<const Real>& prev_cons = S_prev[IntVars::cons].const_array(mfi);
        auto const& temp_rhs_arr  = temp_rhs.const_array(mfi);
        auto const& slow_rhs_cons = S_slow_rhs[IntVars::cons].const_array(mfi);
        const Array4<Real const>& cc_src_arr = cc_src.const_array(mfi);

        // EB: cell-centered volume fraction
        const Array4<const Real>& vfrac_c = (ebfact.get_const_factory())->getVolFrac().const_array(mfi);

        if (step == 0) {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                // EB: skip covered cells
                if (vfrac_c(i,j,k) == zero) { return; }

                cur_cons(i,j,k,Rho_comp)      = prev_cons(i,j,k,Rho_comp) +
                                               dtau * (slow_rhs_cons(i,j,k,Rho_comp) - temp_rhs_arr(i,j,k,Rho_comp));
                cur_cons(i,j,k,RhoTheta_comp) = prev_cons(i,j,k,RhoTheta_comp) +
                                               dtau * (slow_rhs_cons(i,j,k,RhoTheta_comp) - temp_rhs_arr(i,j,k,RhoTheta_comp));
                cur_cons(i,j,k,Rho_comp)      += dtau * cc_src_arr(i,j,k,Rho_comp);
                cur_cons(i,j,k,RhoTheta_comp) += dtau * cc_src_arr(i,j,k,RhoTheta_comp);
            });
        } else {
            ParallelFor(bx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
            {
                // EB: skip covered cells
                if (vfrac_c(i,j,k) == zero) { return; }

                cur_cons(i,j,k,Rho_comp)      += dtau * (slow_rhs_cons(i,j,k,Rho_comp) - temp_rhs_arr(i,j,k,Rho_comp));
                cur_cons(i,j,k,RhoTheta_comp) += dtau * (slow_rhs_cons(i,j,k,RhoTheta_comp) - temp_rhs_arr(i,j,k,RhoTheta_comp));
                cur_cons(i,j,k,Rho_comp)      += dtau * cc_src_arr(i,j,k,Rho_comp);
                cur_cons(i,j,k,RhoTheta_comp) += dtau * cc_src_arr(i,j,k,RhoTheta_comp);
            });
        }

        const Array4<Real>& cur_xmom = S_data[IntVars::xmom].array(mfi);
        const Array4<Real>& cur_ymom = S_data[IntVars::ymom].array(mfi);

        const Array4<Real const>& temp_cur_xmom_arr = temp_cur_xmom.const_array(mfi);
        const Array4<Real const>& temp_cur_ymom_arr = temp_cur_ymom.const_array(mfi);

        // EB: staggered fractions for momentum faces
        const Array4<const Real>& vfrac_u = (ebfact.get_u_const_factory())->getVolFrac().const_array(mfi);
        const Array4<const Real>& vfrac_v = (ebfact.get_v_const_factory())->getVolFrac().const_array(mfi);

        Box tbx = surroundingNodes(bx,0);
        Box tby = surroundingNodes(bx,1);

        ParallelFor(tbx, tby,
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            // EB: only update open x-faces
            if (vfrac_u(i,j,k) > zero) {
                cur_xmom(i,j,k) = temp_cur_xmom_arr(i,j,k);
            }
        },
        [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            // EB: only update open y-faces
            if (vfrac_v(i,j,k) > zero) {
                cur_ymom(i,j,k) = temp_cur_ymom_arr(i,j,k);
            }
        });
    } // mfi
}
