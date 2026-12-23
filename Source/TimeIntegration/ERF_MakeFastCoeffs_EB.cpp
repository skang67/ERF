#include <AMReX.H>
#include <ERF_TI_fast_headers.H>
#include <ERF_EB.H>

using namespace amrex;

/**
 * Function for computing the coefficients for the tridiagonal solver used in the fast
 * integrator (the acoustic substepping) for the EB (terrain-only) case. It reduces to
 * make_fast_coeffs (ConstantDz) when all volume and area fractions are one.
 *
 * Faces that are covered or next to a covered cell get identity rows (A = C = 0, B = 1).
 * At the bottom face of a column, P and Q instead hold gamma R_d pi / dz and N for the
 * explicit W'' in erf_substep_EB. P and Q are stored divided by (1+q).
 *
 * @param[in]  level level of refinement
 * @param[out] fast_coeffs  the coefficients for the tridiagonal solver computed here, and
 *                          beta_s on the w-faces (component 5)
 * @param[in]  S_stage_data solution at the last stage
 * @param[in]  S_stage_prim primitive variables at the last stage
 * @param[in]  pi_stage Exner function evaluated at the last stage
 * @param[in]  geom   Container for geometric information
 * @param[in]  l_use_moisture Are we evolving moisture?
 * @param[in]  gravity       Magnitude of gravity
 * @param[in]  c_p           Coefficient at constant pressure
 * @param[in]  dtau          Fast time step
 * @param[in]  beta_s        Coefficient which determines how implicit vs explicit the solve is
 * @param[in]  phys_bc_type  Physical boundary condition types
 * @param[in]  ebfact        EB factory providing cell flags, fractions and k_terrain
 */

void make_fast_coeffs_EB (int /*level*/,
                          MultiFab& fast_coeffs,
                          Vector<MultiFab>& S_stage_data,
                          const MultiFab& S_stage_prim,
                          const MultiFab& pi_stage,
                          const amrex::Geometry geom,
                          bool l_use_moisture,
                          Real gravity, Real c_p,
                          Real dtau, Real beta_s,
                          amrex::GpuArray<ERF_BC, AMREX_SPACEDIM*2>& phys_bc_type,
                          const eb_& ebfact)
{
    BL_PROFILE_VAR("make_fast_coeffs_EB()",make_fast_coeffs_EB);

    Real beta_2 = myhalf * (one + beta_s);  // multiplies implicit terms

    Real c_v = c_p - R_d;
    Real RvOverRd = R_v / R_d;

    const GpuArray<Real, AMREX_SPACEDIM> dxInv = geom.InvCellSizeArray();
    Real dzi = dxInv[2];

    const Box& domain = geom.Domain();

    MultiFab coeff_A_mf(fast_coeffs, amrex::make_alias, 0, 1);
    MultiFab coeff_B_mf(fast_coeffs, amrex::make_alias, 1, 1);
    MultiFab coeff_C_mf(fast_coeffs, amrex::make_alias, 2, 1);
    MultiFab coeff_P_mf(fast_coeffs, amrex::make_alias, 3, 1);
    MultiFab coeff_Q_mf(fast_coeffs, amrex::make_alias, 4, 1);
    MultiFab  beta_s_mf(fast_coeffs, amrex::make_alias, 5, 1);

    const Real D = dtau * dtau * beta_2 * beta_2 * dzi;

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
    {

    for ( MFIter mfi(S_stage_data[IntVars::cons],TileNoZ()); mfi.isValid(); ++mfi)
    {
        Box bx  = mfi.tilebox();
        Box tbz = surroundingNodes(bx,2);

        const Array4<const Real>& stage_cons  = S_stage_data[IntVars::cons].const_array(mfi);
        const Array4<const Real>& prim        = S_stage_prim.const_array(mfi);
        const Array4<const Real>& pi_stage_ca = pi_stage.const_array(mfi);

        EBCellFlagFab const& flag_c_fab = (ebfact.get_const_factory())->getMultiEBCellFlagFab()[mfi];
        bool l_singlevalued = (flag_c_fab.getType(bx) == FabType::singlevalued);
        const Array4<const EBCellFlag> flag_c  = flag_c_fab.const_array();
        const Array4<const Real      > apz_c   = l_singlevalued ? (ebfact.get_const_factory())->getAreaFrac()[2]->const_array(mfi) : Array4<const Real>{};
        const Array4<const Real      > vfrac_c = (ebfact.get_const_factory())->getVolFrac().const_array(mfi);
        const Array4<const EBCellFlag> flag_w  = (ebfact.get_w_const_factory())->getMultiEBCellFlagFab()[mfi].const_array();
        const Array4<const int       > k_terr  = ebfact.get_k_terrain().const_array(mfi);

        FArrayBox gam_fab; gam_fab.resize(surroundingNodes(bx,2),1,The_Async_Arena());

        auto const& coeffA_a = coeff_A_mf.array(mfi);
        auto const& coeffB_a = coeff_B_mf.array(mfi);
        auto const& coeffC_a = coeff_C_mf.array(mfi);
        auto const& coeffP_a = coeff_P_mf.array(mfi);
        auto const& coeffQ_a = coeff_Q_mf.array(mfi);
        auto const& beta_s_a = beta_s_mf.array(mfi);
        auto const& gam_a    = gam_fab.array();

        // beta_s on the w-faces (uniform for EB)
        ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            beta_s_a(i,j,k) = beta_s;
        });

        Box bx_shrunk_in_k = bx;
        int klo = tbz.smallEnd(2);
        int khi = tbz.bigEnd(2);
        bx_shrunk_in_k.setSmall(2,klo+1);
        bx_shrunk_in_k.setBig(2,khi-1);

        const int bx_hiz = bx.bigEnd(2);

        // ---- Compute A, B, C, P, Q coefficients on the interior faces ----
        ParallelFor(bx_shrunk_in_k, [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            // Identity row unless overwritten below
            coeffA_a(i,j,k) = zero;
            coeffB_a(i,j,k) = one;
            coeffC_a(i,j,k) = zero;
            coeffP_a(i,j,k) = zero;
            coeffQ_a(i,j,k) = zero;

            if (flag_w(i,j,k).isCovered()) { return; }

            const bool open_lo = !flag_c(i,j,k-1).isCovered();
            const bool open_hi = !flag_c(i,j,k  ).isCovered();

            if (open_lo && open_hi) {

                // Face weights: lam of the cell above (k), (1-lam) of the cell below (k-1)
                Real lam = vfrac_c(i,j,k) / (vfrac_c(i,j,k) + vfrac_c(i,j,k-1));

                Real pi_c = (one-lam) * pi_stage_ca(i,j,k-1) + lam * pi_stage_ca(i,j,k);

                Real qv_p = (l_use_moisture) ? prim(i,j,k  ,PrimQ1_comp) : zero;
                Real qv_q = (l_use_moisture) ? prim(i,j,k-1,PrimQ1_comp) : zero;

                Real Thm_hi = stage_cons(i,j,k  ,RhoTheta_comp) * (one + RvOverRd*qv_p);
                Real Thm_lo = stage_cons(i,j,k-1,RhoTheta_comp) * (one + RvOverRd*qv_q);
                Real Thm_grad = dzi * ( Thm_hi - Thm_lo );

                Real coeff_P = -Gamma * R_d * dzi * pi_c * (one + RvOverRd*qv_p)
                             -  lam * Gamma * R_d * R_d * Thm_grad * pi_stage_ca(i,j,k  ) /
                             (  c_v * stage_cons(i,j,k  ,RhoTheta_comp) );

                Real coeff_Q =  Gamma * R_d * dzi * pi_c * (one + RvOverRd*qv_q)
                             -  (one-lam) * Gamma * R_d * R_d * Thm_grad * pi_stage_ca(i,j,k-1) /
                             (  c_v * stage_cons(i,j,k-1,RhoTheta_comp) );

                if (l_use_moisture) {
                    Real q = (one-lam) * ( prim(i,j,k-1,PrimQ1_comp) + prim(i,j,k-1,PrimQ2_comp) )
                           +       lam * ( prim(i,j,k  ,PrimQ1_comp) + prim(i,j,k  ,PrimQ2_comp) );
                    coeff_P /= (one + q);
                    coeff_Q /= (one + q);
                }

                // Stored after the moisture normalization so that the RHS in erf_substep_EB
                // uses the same vertical fast pressure gradient as the implicit system
                coeffP_a(i,j,k) = coeff_P;
                coeffQ_a(i,j,k) = coeff_Q;

                // Volume-weighted theta^t on faces k-1, k, k+1.  The denominators are positive
                // because cells k-1 and k are open.
                Real theta_t_lo  = ( vfrac_c(i,j,k-2) * prim(i,j,k-2,PrimTheta_comp)
                                   + vfrac_c(i,j,k-1) * prim(i,j,k-1,PrimTheta_comp) )
                                 / ( vfrac_c(i,j,k-2) + vfrac_c(i,j,k-1) );
                Real theta_t_mid = (one-lam) * prim(i,j,k-1,PrimTheta_comp) + lam * prim(i,j,k,PrimTheta_comp);
                Real theta_t_hi  = ( vfrac_c(i,j,k  ) * prim(i,j,k  ,PrimTheta_comp)
                                   + vfrac_c(i,j,k+1) * prim(i,j,k+1,PrimTheta_comp) )
                                 / ( vfrac_c(i,j,k  ) + vfrac_c(i,j,k+1) );

                Real apz_km1 = l_singlevalued ? apz_c(i,j,k-1) : one;
                Real apz_k   = l_singlevalued ? apz_c(i,j,k  ) : one;
                Real apz_kp1 = l_singlevalued ? apz_c(i,j,k+1) : one;

                coeffA_a(i,j,k) = apz_km1 / vfrac_c(i,j,k-1) * D * ( (one-lam) * gravity - coeff_Q * theta_t_lo );
                coeffC_a(i,j,k) = apz_kp1 / vfrac_c(i,j,k  ) * D * ( coeff_P * theta_t_hi - lam * gravity );
                coeffB_a(i,j,k) = one + apz_k * D * ( (       lam  * gravity - coeff_P * theta_t_mid) / vfrac_c(i,j,k  )
                                                    + (coeff_Q * theta_t_mid - (one-lam) * gravity  ) / vfrac_c(i,j,k-1) );

            } else if (open_hi) {

                // Bottom face of the column (cell k-1 covered): identity row here, and W'' is
                // evaluated explicitly in erf_substep_EB, with the one-sided gradient of
                // Theta^t_m from cells k and k+1 in N_k
                const bool use_kp1 = (k+1 <= bx_hiz) && !flag_c(i,j,k+1).isCovered();

                Real qv_0 = (l_use_moisture) ? prim(i,j,k  ,PrimQ1_comp) : zero;
                Real qv_1 = (l_use_moisture && use_kp1) ? prim(i,j,k+1,PrimQ1_comp) : zero;

                Real Thm_0 = stage_cons(i,j,k,RhoTheta_comp) * (one + RvOverRd*qv_0);
                Real Thm_1 = (use_kp1) ? stage_cons(i,j,k+1,RhoTheta_comp) * (one + RvOverRd*qv_1) : Thm_0;

                Real Thm_grad = dzi * ( Thm_1 - Thm_0 );

                Real coeff_G =  Gamma * R_d * dzi * pi_stage_ca(i,j,k);
                Real coeff_N = -Gamma * R_d * R_d * Thm_grad * pi_stage_ca(i,j,k) /
                               ( c_v * stage_cons(i,j,k,RhoTheta_comp) );

                if (l_use_moisture) {
                    Real q = prim(i,j,k,PrimQ1_comp) + prim(i,j,k,PrimQ2_comp);
                    coeff_G /= (one + q);
                    coeff_N /= (one + q);
                }

                coeffP_a(i,j,k) = coeff_G;
                coeffQ_a(i,j,k) = coeff_N;
            }
            // else: cell k covered with k-1 open (wall above); W'' = 0
        });

        // ---- Boundary rows and LU factorization (variable-length per column) ----
        amrex::Box b2d = tbz; // Copy constructor
        b2d.setRange(2,0);

        auto const lo = amrex::lbound(bx);
        auto const hi = amrex::ubound(bx);

        auto const domhi = amrex::ubound(domain);

        const bool l_outflow_top = (hi.z == domhi.z) &&
            (phys_bc_type[5] == ERF_BC::outflow or phys_bc_type[5] == ERF_BC::ho_outflow);

        // NOTE: coeffB_a holds the inverse of the pivot after this, and gam_a = C * inv(pivot).
        //       Rows below k_terrain are identity rows (A = C = 0, B = 1), so starting the
        //       elimination at k_terrain, or below it, gives the same result.
        {
        BL_PROFILE("make_coeffs_EB_b2d_loop");

#ifdef AMREX_USE_GPU
        ParallelFor(b2d, [=] AMREX_GPU_DEVICE (int i, int j, int) {

            // Bottom of the grid: Dirichlet
            coeffA_a(i,j,lo.z) = zero;
            coeffB_a(i,j,lo.z) = one;
            coeffC_a(i,j,lo.z) = zero;
            coeffP_a(i,j,lo.z) = zero;
            coeffQ_a(i,j,lo.z) = zero;

            // Top of the grid: Dirichlet, UNLESS at the top of the domain with an outflow
            // boundary, where we use a homogeneous Neumann condition
            coeffA_a(i,j,hi.z+1) = (l_outflow_top) ? -one : zero;
            coeffB_a(i,j,hi.z+1) = one;
            coeffC_a(i,j,hi.z+1) = zero;
            coeffP_a(i,j,hi.z+1) = zero;
            coeffQ_a(i,j,hi.z+1) = zero;

            // k_terrain is stored at k = 0; clamp it to this grid
            int k_start = amrex::max(k_terr(i,j,0), lo.z);
            if (k_start > hi.z+1) { return; }

            coeffB_a(i,j,k_start) = one / coeffB_a(i,j,k_start);
            gam_a(i,j,k_start)    = coeffC_a(i,j,k_start) * coeffB_a(i,j,k_start);
            for (int k = k_start+1; k <= hi.z+1; k++) {
                coeffB_a(i,j,k) = one / ( coeffB_a(i,j,k) - coeffA_a(i,j,k)*gam_a(i,j,k-1) );
                gam_a(i,j,k)    = coeffC_a(i,j,k) * coeffB_a(i,j,k);
            }
        });
#else
        for (int j = lo.y; j <= hi.y; ++j) {
            AMREX_PRAGMA_SIMD
            for (int i = lo.x; i <= hi.x; ++i) {
                // Bottom of the grid: Dirichlet
                coeffA_a(i,j,lo.z) = zero;
                coeffB_a(i,j,lo.z) = one;
                coeffC_a(i,j,lo.z) = zero;
                coeffP_a(i,j,lo.z) = zero;
                coeffQ_a(i,j,lo.z) = zero;

                // Top of the grid: Dirichlet, or homogeneous Neumann for an outflow top
                coeffA_a(i,j,hi.z+1) = (l_outflow_top) ? -one : zero;
                coeffB_a(i,j,hi.z+1) = one;
                coeffC_a(i,j,hi.z+1) = zero;
                coeffP_a(i,j,hi.z+1) = zero;
                coeffQ_a(i,j,hi.z+1) = zero;
            }
        }

        // Tile-wide start of the elimination, to keep the loops over i vectorized
        int k_min = hi.z + 2;
        for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                k_min = std::min(k_min, std::max(k_terr(i,j,0), lo.z));
            }
        }
        if (k_min <= hi.z+1) {
            for (int j = lo.y; j <= hi.y; ++j) {
                AMREX_PRAGMA_SIMD
                for (int i = lo.x; i <= hi.x; ++i) {
                    coeffB_a(i,j,k_min) = one / coeffB_a(i,j,k_min);
                    gam_a(i,j,k_min)    = coeffC_a(i,j,k_min) * coeffB_a(i,j,k_min);
                }
            }
            for (int k = k_min+1; k <= hi.z+1; ++k) {
                for (int j = lo.y; j <= hi.y; ++j) {
                    AMREX_PRAGMA_SIMD
                    for (int i = lo.x; i <= hi.x; ++i) {
                        coeffB_a(i,j,k) = one / ( coeffB_a(i,j,k) - coeffA_a(i,j,k)*gam_a(i,j,k-1) );
                        gam_a(i,j,k)    = coeffC_a(i,j,k) * coeffB_a(i,j,k);
                    }
                }
            }
        }
#endif
        } // end profile
    } // mfi
    } // omp
}
