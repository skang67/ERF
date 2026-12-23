#include "ERF_SrcHeaders.H"
#include <ERF_EBRedistribute.H>

/**
 *  Wrapper for calling the routine that creates the fast RHS
 */
auto acoustic_substepping_fun = [&,one_d=one,zero_d=zero](int fast_step, int n_sub, int nrk,
                                    Vector<MultiFab>& S_slow_rhs,
                                    const Vector<MultiFab>& S_old,
                                    Vector<MultiFab>& S_stage,
                                    Vector<MultiFab>& S_data,
                                    const double dtau,
                                    const double /*slow_dt*/, // MRI's full timestep: use n_sub*dtau for this stage
                                    const Real inv_fac,
                                    const double old_substep_time,
                                    const double new_substep_time)
{
        BL_PROFILE("acoustic_substepping_fun");
        if (verbose) amrex::Print() << "Fast time integration at level " << level
                                    << std::setprecision(timeprecision)
                                    << " from " << old_substep_time << " to " << new_substep_time
                                    << " with dt = " << dtau << std::endl;

        // Define beta_s here so that it is consistent between where we make the fast coefficients
        //    and where we use them
        // Per p2902 of Klemp-Skamarock-Dudhia-2007
        // beta_s = -one : fully explicit
        // beta_s =  one : fully implicit
        // With erf.use_variable_beta_s, beta_s instead varies on the w-faces with the terrain
        //    slope and the vertical acoustic Courant number (see make_fast_coeffs); the substeps
        //    take it from fast_coeffs either way
        Real beta_s;
        bool l_variable_beta_s;
        if (solverChoice.timestepping_type[level] == TimesteppingType::RK3_ImplicitSubstep) {
            beta_s = solverChoice.beta_s;
            l_variable_beta_s = solverChoice.use_variable_beta_s;
        } else { // Fully explicit
            beta_s = -one_d;
            l_variable_beta_s = false;
        }

        // On a moving fitted mesh the w equation is divided by the face volume at the end of the
        // sub-step, so the face metric of the vertical pressure gradient and the volume dividing the
        // vertical flux divergence in the implicit solve are both those of the new mesh.  The lateral
        // pressure gradients take their metrics from the mesh at the start of the sub-step, and the
        // change of the metric terms since the stage time acts on the complete stage pressure
        const bool l_moving_mesh = (solverChoice.terrain_type == TerrainType::MovingFittedMesh);

        const GpuArray<Real, AMREX_SPACEDIM> dxInv = fine_geom.InvCellSizeArray();

        // Canopy data for mom sources
        MultiFab* forest_drag = (solverChoice.do_forest_drag) ?
            m_forest_drag[level]->get_drag_field() : nullptr;

        // Immersed Forcing
        MultiFab* terrain_blank = (solverChoice.terrain_type == TerrainType::ImmersedForcing ||
                                   solverChoice.buildings_type == BuildingsType::ImmersedForcing ) ?
            terrain_blanking[level].get() : nullptr;
        MultiFab* terrain_blank_xface = (solverChoice.terrain_type == TerrainType::ImmersedForcing ||
                                         solverChoice.buildings_type == BuildingsType::ImmersedForcing ) ?
            terrain_blanking_xface[level].get() : nullptr;
        MultiFab* terrain_blank_yface = (solverChoice.terrain_type == TerrainType::ImmersedForcing ||
                                         solverChoice.buildings_type == BuildingsType::ImmersedForcing ) ?
            terrain_blanking_yface[level].get() : nullptr;
        MultiFab* terrain_blank_zface = (solverChoice.terrain_type == TerrainType::ImmersedForcing ||
                                         solverChoice.buildings_type == BuildingsType::ImmersedForcing ) ?
            terrain_blanking_zface[level].get() : nullptr;

        Vector<MultiFab> Svec_to_use;
        if (fast_step == 0) {
            // If this is the first substep we pass in S_old as the previous step's solution
            Svec_to_use.push_back(MultiFab(S_old[IntVars::cons],make_alias,0,S_old[IntVars::cons].nComp()));
            Svec_to_use.push_back(MultiFab(S_old[IntVars::xmom],make_alias,0,1));
            Svec_to_use.push_back(MultiFab(S_old[IntVars::ymom],make_alias,0,1));
            Svec_to_use.push_back(MultiFab(S_old[IntVars::zmom],make_alias,0,1));
        } else {
            // If this is not the first substep we pass in S_data as the previous step's solution
            Svec_to_use.push_back(MultiFab(S_data[IntVars::cons],make_alias,0,S_data[IntVars::cons].nComp()));
            Svec_to_use.push_back(MultiFab(S_data[IntVars::xmom],make_alias,0,1));
            Svec_to_use.push_back(MultiFab(S_data[IntVars::ymom],make_alias,0,1));
            Svec_to_use.push_back(MultiFab(S_data[IntVars::zmom],make_alias,0,1));
        }

        // Get planar averages from persistent storage for immersed forcing in fast substeps
        bool l_use_IF = (solverChoice.terrain_type == TerrainType::ImmersedForcing ||
                         solverChoice.buildings_type == BuildingsType::ImmersedForcing);
        Table1D<Real> r_avg_to_pass = l_use_IF ? r_plane_avg[level].table() : Table1D<Real>();
        Table1D<Real> t_avg_to_pass = l_use_IF ? t_plane_avg[level].table() : Table1D<Real>();

        make_sources(level, nrk, dtau, old_substep_time,
                     Svec_to_use, S_prim, cc_src, base_state[level], z_phys_cc[level].get(),
                     xvel_new, yvel_new, zvel_new,
                     qheating_rates[level].get(),
                     terrain_blank, fine_geom, solverChoice,
                     mapfac[level],
                     rhotheta_src[level].get(), rhoqt_src[level].get(),
                     dptr_wbar_sub, d_rayleigh_ptrs_at_lev,
                     d_sinesq_at_lev,
                     turbPert,
                     r_avg_to_pass, t_avg_to_pass,
                     forest_drag, &S_old[IntVars::cons],
                     false);

        // *************************************************************************
        // Set up flux registers if using two_way coupling
        // *************************************************************************
        const bool l_reflux = IsRefluxStage(solverChoice, level, finest_level, nrk);

        YAFluxRegister* fr_as_crse = nullptr;
        YAFluxRegister* fr_as_fine = nullptr;
        if (l_reflux) {
            if (level < finest_level) {
                fr_as_crse = getAdvFluxReg(level+1);
            }
            if (level > 0) {
                fr_as_fine = getAdvFluxReg(level);
            }
        }

        MultiFab base_to_use;
        if ( solverChoice.terrain_type == TerrainType::MovingFittedMesh ) {
            base_to_use = MultiFab(base_state_new[level], make_alias, 0, BaseState::num_comps);
        } else {
            base_to_use = MultiFab(base_state[level], make_alias, 0, BaseState::num_comps);
        }

        make_mom_sources(level, old_substep_time, dtau, Svec_to_use,
                         z_phys_nd[level].get(), z_phys_cc[level].get(), stretched_dz_h[level],
                         xvel_new, yvel_new, zvel_new,
                         xmom_src, ymom_src, zmom_src,
                         base_to_use, forest_drag, terrain_blank,
                         terrain_blank_xface, terrain_blank_yface, terrain_blank_zface,
                         cosPhi_m[level].get(), sinPhi_m[level].get(), fine_geom, solverChoice,
                         mapfac[level],
                         (solverChoice.have_geo_wind_profile) ? d_u_geos[level].data() : nullptr,
                         (solverChoice.have_geo_wind_profile) ? d_v_geos[level].data() : nullptr,
                         dptr_wbar_sub, d_rayleigh_ptrs_at_lev,
                         d_sinesq_at_lev, d_sinesq_stag_at_lev, d_sponge_ptrs_at_lev,
                         (solverChoice.custom_binary_lateral_forcing? &forecast_state_interp[level] : nullptr),
                         sounding_at_level(level), lsf_at_level(level), lsf_data[level],
                         get_eb(level), false, if_level_creation_time[level]);

        // Moving terrain
        std::unique_ptr<MultiFab> z_t_pert;
        if ( solverChoice.terrain_type == TerrainType::MovingFittedMesh )
        {
            z_t_pert = std::make_unique<MultiFab>(S_data[IntVars::zmom].boxArray(), S_data[IntVars::zmom].DistributionMap(), 1, 1);
            update_terrain_substep(level, old_substep_time, new_substep_time, dtau, S_data, z_t_pert);
        }

        bool l_use_moisture = ( solverChoice.moisture_type != MoistureType::None );

        // EB: state redistribution of the slow RHS R^t, once per stage (at the first substep),
        // over the stage step n_sub*dtau, as the no-substep path does over its step: rho and
        // (rho theta) with the perturbation from the base state as the reference state, and the
        // momenta on their staggered control volumes. The substeps then use the redistributed R^t.
        if (solverChoice.terrain_type == TerrainType::EB && fast_step == 0)
        {
            BL_PROFILE("substep_fun_redistribute_slow_rhs");
            const Real stage_dt = static_cast<Real>(n_sub * dtau);
            const GpuArray<int, IntVars::NumTypes> ncomp_fast = {2,1,1,1};

            Vector<MultiFab> dUdt(IntVars::NumTypes);
            dUdt[IntVars::cons].define(ba, dm, ncomp_fast[IntVars::cons], S_slow_rhs[IntVars::cons].nGrow(),
                                       MFInfo(), EBFactory(level));
            for (int i = 1; i <= AMREX_SPACEDIM; ++i) {
                dUdt[i].define(S_slow_rhs[i].boxArray(), S_slow_rhs[i].DistributionMap(),
                               ncomp_fast[i], S_slow_rhs[i].nGrow());
            }
            for (int i = 0; i <= AMREX_SPACEDIM; ++i) {
                // Ghost cells are read by redistribute_term, which operates on grown boxes; it
                // fills the interior and periodic ones
                MultiFab::Copy(dUdt[i], S_slow_rhs[i], 0, 0, ncomp_fast[i], S_slow_rhs[i].nGrow());
                dUdt[i].setDomainBndry(bogus_large_value, 0, ncomp_fast[i], fine_geom);
            }

            BCRec const* bc_ptr_d = domain_bcs_type_d.data();
            IntVect ngv_pert = S_old[IntVars::cons].nGrowVect();

            // (rho - rho0, rho theta - rho0 theta0) at the start of the step (all components, as
            // redistribute_term expects the state to have those of the result)
            MultiFab S_pert_cons(ba, dm, S_old[IntVars::cons].nComp(), ngv_pert, MFInfo(), EBFactory(level));
            MultiFab rt0(ba, dm, 1, ngv_pert, MFInfo(), EBFactory(level));
            MultiFab::Copy(S_pert_cons, S_old[IntVars::cons], 0, 0, S_pert_cons.nComp(), ngv_pert);
            MultiFab::Copy(rt0, base_state[level], BaseState::th0_comp, 0, 1, ngv_pert);
            MultiFab::Multiply(rt0, base_state[level], BaseState::r0_comp, 0, 1, ngv_pert);
            MultiFab::Subtract(S_pert_cons, base_state[level], BaseState::r0_comp, Rho_comp, 1, ngv_pert);
            MultiFab::Subtract(S_pert_cons, rt0, 0, RhoTheta_comp, 1, ngv_pert);

            // redistribute_term writes the first ncomp components of S_slow_rhs; the slow
            // variables in the other components are left as they are
            redistribute_term(ncomp_fast[IntVars::cons], fine_geom, S_slow_rhs[IntVars::cons], dUdt[IntVars::cons],
                              S_pert_cons, EBFactory(level), bc_ptr_d, stage_dt);
            redistribute_term(ncomp_fast[IntVars::xmom], fine_geom, S_slow_rhs[IntVars::xmom], dUdt[IntVars::xmom],
                              S_old[IntVars::xmom], *(get_eb(level).get_u_const_factory()), bc_ptr_d, stage_dt, IntVars::xmom);
            redistribute_term(ncomp_fast[IntVars::ymom], fine_geom, S_slow_rhs[IntVars::ymom], dUdt[IntVars::ymom],
                              S_old[IntVars::ymom], *(get_eb(level).get_v_const_factory()), bc_ptr_d, stage_dt, IntVars::ymom);
            redistribute_term(ncomp_fast[IntVars::zmom], fine_geom, S_slow_rhs[IntVars::zmom], dUdt[IntVars::zmom],
                              S_old[IntVars::zmom], *(get_eb(level).get_w_const_factory()), bc_ptr_d, stage_dt, IntVars::zmom);
        }

        if ( (fast_step == 0) || (solverChoice.terrain_type == TerrainType::MovingFittedMesh) )
        {
            if (solverChoice.terrain_type == TerrainType::EB) {
                make_fast_coeffs_EB(level, fast_coeffs, S_stage, S_prim, pi_stage, fine_geom,
                                    l_use_moisture, solverChoice.gravity, solverChoice.c_p,
                                    dtau, beta_s, phys_bc_type, get_eb(level));
            } else {
                make_fast_coeffs(level, fast_coeffs, S_stage, S_prim, pi_stage, fine_geom,
                                 l_use_moisture, SolverChoice::mesh_type, solverChoice.gravity, solverChoice.c_p,
                                 (l_moving_mesh ? detJ_cc_new[level] : detJ_cc[level]), dtau, beta_s,
                                 z_phys_cc[level].get(), z_phys_nd[level].get(),
                                 !l_moving_mesh && solverChoice.zcc_vertical_metric(level),
                                 l_variable_beta_s, solverChoice.beta_s_lambda, phys_bc_type);
            }
        }

        bool l_rayleigh_implicit = solverChoice.rayleigh_implicit_w(level);
        Real l_damp_coef         = solverChoice.dampingChoice.rayleigh_dampcoef;

        // The coarse/fine face fluxes of the last RK stage (ERF_CFFluxHistory.cpp): a coarse
        // level records those of each substep, a fine level takes the coarse ones.  Not done
        // with moving terrain (cf_flux_history_active).
        CFFaceFluxes cf_fluxes;
        Array<MultiFab, AMREX_SPACEDIM> cf_rec;
        MultiFab cf_rec_om, cf_rec_om_old;
        const bool cf_terrain = (solverChoice.mesh_type == MeshType::VariableDz);
        // This is the last RK stage, whose fluxes are the step's, under either coupling
        // (cf_flux_history_active excludes the anelastic levels)
        const bool cf_stage   = (StageFluxWeight(solverChoice, level, nrk) > Real(0));
        const bool cf_record  = cf_stage && cf_flux_history_active(level);
        const bool cf_impose  = cf_stage && (level > 0) && cf_flux_history_active(level-1);
        if (cf_record) {
            const int mom[AMREX_SPACEDIM] = {AMREX_D_DECL(IntVars::xmom, IntVars::ymom, IntVars::zmom)};
            // A fine level that advances its x- and y- coarse/fine faces itself takes only the
            // z-fluxes (ERF_CFFineMomentum.cpp)
            const int dir_lo = cf_fine_momentum_active(level+1) ? 2 : 0;
            for (int dir = dir_lo; dir < AMREX_SPACEDIM; ++dir) {
                cf_rec[dir].define(S_data[mom[dir]].boxArray(), S_data[mom[dir]].DistributionMap(), 1, 0);
                cf_fluxes.rec[dir] = &cf_rec[dir];
            }
            // With terrain the z-faces hold Omega, which the substep records itself
            if (cf_terrain) {
                cf_rec_om.define(S_data[IntVars::zmom].boxArray(), S_data[IntVars::zmom].DistributionMap(), 1, 0);
                cf_fluxes.rec_w = &cf_rec_om;
                if (fast_step == 0) {
                    cf_rec_om_old.define(S_data[IntVars::zmom].boxArray(), S_data[IntVars::zmom].DistributionMap(), 1, 0);
                    cf_fluxes.rec_w_old = &cf_rec_om_old;
                }
            }
        }
        if (cf_impose) {
            cf_flux_history_targets(level, static_cast<Real>(old_substep_time),
                                           static_cast<Real>(new_substep_time));
            CFFluxHistory& H = cf_flux_history(level);
            // A level that advances its x- and y- coarse/fine faces itself takes only the z-fluxes
            for (int dir = cf_fine_momentum_active(level) ? 2 : 0; dir < AMREX_SPACEDIM; ++dir) {
                cf_fluxes.tgt[dir] = &H.tgt[dir];
            }
            cf_fluxes.tgt_w = &H.tgt_w;
        }

        // On a flat mesh (ERF_CFFineMomentum.cpp) a fine level advances the momentum on its x- and
        // y- coarse/fine faces itself, in every stage, with the gradient from its first cell to the
        // coarse cell outside; a coarse level records those coarse cells
        const bool cf_fine_mom     = (level > 0) && cf_fine_momentum_active(level);
        const bool cf_record_cells = cf_stage && cf_fine_momentum_active(level+1);
        if (cf_fine_mom) {
            if (nrk > 0 || fast_step > 0) {
                cf_fine_momentum_targets(level, cf_stage_time, old_substep_time, dtau,
                                         fast_step > 0, solverChoice.beta_d, cf_stage);
                CFFluxHistory& H = cf_flux_history(level);
                const IntVect rr = refRatio(level-1);
                for (int dir = 0; dir < 2; ++dir) {
                    cf_fluxes.cmp[dir]     = &H.cmp[dir];
                    cf_fluxes.cmp_fac[dir] = Real(2) / Real(rr[dir] + 1);
                }
            }
        }

        // Lateral walls: faces through which no mass passes. The substeps keep the
        // normal momentum there at its stage value (a lateral surface layer sets the normal
        // velocity to zero, as a slip wall does)
        auto is_wall = [&] (int ori) {
            const ERF_BC bc = phys_bc_type[ori];
            return bc == ERF_BC::slip_wall || bc == ERF_BC::no_slip_wall || bc == ERF_BC::symmetry ||
                   bc == ERF_BC::surface_layer;
        };
        const GpuArray<bool,4> lateral_walls{is_wall(Orientation::xlo()), is_wall(Orientation::xhi()),
                                             is_wall(Orientation::ylo()), is_wall(Orientation::yhi())};

        if ( solverChoice.terrain_type == TerrainType::MovingFittedMesh )
        {
            erf_substep_MT(fast_step, nrk, level, finest_level,
                           S_slow_rhs, Svec_to_use, S_stage, S_prim, qt, pi_stage, p_stage, fast_coeffs,
                           S_data, lagged_delta_rt[level], avg_xmom[level], avg_ymom[level], avg_zmom[level],
                           cc_src, xmom_src, ymom_src, zmom_src,
                           fine_geom,
                           solverChoice.gravity, solverChoice.use_lagged_delta_rt,
                           z_t_rk[level], z_t_pert.get(),
                           z_phys_nd[level], z_phys_nd_new[level], z_phys_nd_src[level],
                             detJ_cc[level],   detJ_cc_new[level],   detJ_cc_src[level],
                           dtau, inv_fac, mapfac[level],
                           fr_as_crse, fr_as_fine, l_use_moisture, l_reflux, solverChoice.use_real_bcs,
                           (l_rayleigh_implicit) ? d_sinesq_stag_ptrs[level].data() : nullptr, l_damp_coef,
                           solverChoice.beta_d, lateral_walls);

        } else if (cf_terrain) {

            erf_substep_T(fast_step, nrk, level, finest_level,
                          S_slow_rhs, Svec_to_use, S_stage, S_prim, qt, pi_stage, fast_coeffs,
                          S_data, lagged_delta_rt[level], avg_xmom[level], avg_ymom[level], avg_zmom[level],
                          cc_src, xmom_src, ymom_src, zmom_src,
                          fine_geom, solverChoice.gravity,
                          z_phys_nd[level], detJ_cc[level], *ax[level], *ay[level], dtau, inv_fac,
                          mapfac[level],
                          fr_as_crse, fr_as_fine, l_use_moisture, l_reflux, solverChoice.use_real_bcs,
                          (l_rayleigh_implicit) ? d_sinesq_stag_ptrs[level].data() : nullptr, l_damp_coef,
                          solverChoice.beta_d, cf_fluxes, lateral_walls);

        } else if (solverChoice.terrain_type == TerrainType::EB) {

            erf_substep_EB(fast_step, nrk, level, finest_level,
                           S_slow_rhs, Svec_to_use, S_stage, S_prim, qt, pi_stage, fast_coeffs,
                           S_data, lagged_delta_rt[level], avg_xmom[level], avg_ymom[level], avg_zmom[level],
                           cc_src, xmom_src, ymom_src, zmom_src,
                           fine_geom, solverChoice.gravity, stretched_dz_d[level],
                           dtau, beta_s, inv_fac, mapfac[level],
                           fr_as_crse, fr_as_fine, l_use_moisture, l_reflux, solverChoice.use_real_bcs,
                           (l_rayleigh_implicit) ? d_sinesq_stag_ptrs[level].data() : nullptr, l_damp_coef,
                           cf_fluxes, lateral_walls, domain_bcs_type_d.data(), get_eb(level));

        } else {

            erf_substep_NS(fast_step, nrk, level, finest_level,
                           S_slow_rhs, Svec_to_use, S_stage, S_prim, qt, pi_stage, fast_coeffs,
                           S_data, lagged_delta_rt[level], avg_xmom[level], avg_ymom[level], avg_zmom[level],
                           cc_src, xmom_src, ymom_src, zmom_src,
                           fine_geom, solverChoice.gravity, stretched_dz_d[level],
                           dtau, inv_fac, mapfac[level],
                           fr_as_crse, fr_as_fine, l_use_moisture, l_reflux, solverChoice.use_real_bcs,
                           (l_rayleigh_implicit) ? d_sinesq_stag_ptrs[level].data() : nullptr, l_damp_coef,
                           solverChoice.beta_d, cf_fluxes, lateral_walls);
        }

        // The vertical quantity at the start and end of the substep: Omega, recorded by the
        // substep, with terrain; (rho w) without it, where Svec_to_use holds (rho w) at the start
        // of the stage when fast_step is 0, the only substep at which the record reads it
        if (cf_record) {
            const MultiFab& w_old = (cf_terrain) ? ((fast_step == 0) ? cf_rec_om_old : cf_rec_om)
                                                 : Svec_to_use[IntVars::zmom];
            const MultiFab& w_new = (cf_terrain) ? cf_rec_om : S_data[IntVars::zmom];
            cf_flux_history_record(level, fast_step, n_sub,
                                   static_cast<Real>(old_substep_time), static_cast<Real>(new_substep_time),
                                   cf_rec, w_old, w_new);
        }

        // Even if we update all the conserved variables we don't need
        // to fillpatch the slow ones every acoustic substep

        // NOTE: Numerical diffusion is tested on in FillPatchIntermediate and dictates the size of the
        //       box over which VelocityToMomentum is computed. V2M requires one more ghost cell be
        //       filled for rho than velocity. This logical condition ensures we fill enough ghost cells
        //       when use_num_diff is true.
        int ng_cons = S_data[IntVars::cons].nGrowVect().max() - 1;
        int ng_vel  = S_data[IntVars::xmom].nGrowVect().max();
        if (!solverChoice.use_num_diff) {
            ng_cons = 1;
            ng_vel  = 1;
        }

        if ( (solverChoice.vert_implicit_fac[level][nrk] > zero_d) &&
             !solverChoice.implicit_before_substep                 &&
             (fast_step == n_sub-1) )
        {
            // The solves read the ghost cells of S_data: rho and the momenta at the walls and
            // above and below a column that ends at a coarse/fine boundary, and rho beside the
            // faces at a grid edge.  They are filled only at the end of each substep (below),
            // so here they still hold those of the previous substep -- or nothing at all in a
            // stage with a single substep.  Fill them at the time this substep reaches; the
            // fill at the end of the substep then refreshes them after the solves.
            apply_bcs(S_data, new_substep_time, ng_cons, ng_vel, fast_only=true, vel_and_mom_synced=false);

            // The interval actually advanced by this RK stage -- NOT the full MRI timestep
            const Real stage_dt = static_cast<Real>(n_sub * dtau);
            MultiFab scratch(S_data[IntVars::cons], make_alias, 0, 2);
            MultiFab scratch_xmom(S_data[IntVars::xmom], make_alias, 0, 1);
            MultiFab scratch_ymom(S_data[IntVars::ymom], make_alias, 0, 1);
#include "ERF_ImplicitPre.H"

            // As in slow_rhs_fun_pre: in the stage whose fluxes are refluxed, add the implicit
            // part of the vertical (rho theta) diffusion to the flux registers
            if (solverChoice.do_implicit_thermal_diffusion(level)) {
                AddImplicitVerticalFluxesToRegisters(level, nrk, stage_dt, scratch,
                                                     {RhoTheta_comp}, fr_as_crse, fr_as_fine);
            }
        }

        // Apply vertical velocity damping at the end of the timestep
        if ( (solverChoice.dampingChoice.w_damping) &&
             (nrk == 2) &&
             (fast_step == n_sub-1))
        {
            amrex::Real w_damping_const = solverChoice.dampingChoice.w_damping_const;
            amrex::Real w_damping_coeff = solverChoice.dampingChoice.w_damping_coeff;
            amrex::Real cflw_lim        = solverChoice.dampingChoice.w_damping_cfl;

#ifndef AMREX_USE_GPU
            // Each tile collects its messages and they are printed in tile order after
            // the loop, so the output is the same whatever the number of threads
            amrex::Vector<std::string> w_damping_msgs(
                MFIter(S_data[IntVars::cons],TilingIfNotGPU()).length());
#endif

#ifdef _OPENMP
#pragma omp parallel if (amrex::Gpu::notInLaunchRegion())
#endif
            for ( MFIter mfi(S_data[IntVars::cons],TilingIfNotGPU()); mfi.isValid(); ++mfi)
            {
                Box tbz = mfi.nodaltilebox(2);
#ifndef AMREX_USE_GPU
                std::string* tile_msgs = &w_damping_msgs[mfi.tileIndex()];
#endif

                const Array4<const Real>& z_nd_arr  = z_phys_nd[level]->const_array(mfi);

                const Array4<const Real>& cell_data = S_data[IntVars::cons].const_array(mfi);
                const Array4<      Real>& rho_w     = S_data[IntVars::zmom].array(mfi);

                ParallelFor(tbz, [=] AMREX_GPU_DEVICE (int i, int j, int k)
                {
                    Real dzInv;
                    if (z_nd_arr) {
                        // average z_nd to face then diff
                        if (k == domain.smallEnd(2)) {
                            dzInv = amrex::Real(4.0) / (
                                z_nd_arr(i  ,j  ,k+1) - z_nd_arr(i  ,j  ,k)
                              + z_nd_arr(i+1,j  ,k+1) - z_nd_arr(i+1,j  ,k)
                              + z_nd_arr(i  ,j+1,k+1) - z_nd_arr(i  ,j+1,k)
                              + z_nd_arr(i+1,j+1,k+1) - z_nd_arr(i+1,j+1,k) );
                        } else if (k == domain.bigEnd(2)+1) {
                            dzInv = amrex::Real(4.0) / (
                                z_nd_arr(i  ,j  ,k) - z_nd_arr(i  ,j  ,k-1)
                              + z_nd_arr(i+1,j  ,k) - z_nd_arr(i+1,j  ,k-1)
                              + z_nd_arr(i  ,j+1,k) - z_nd_arr(i  ,j+1,k-1)
                              + z_nd_arr(i+1,j+1,k) - z_nd_arr(i+1,j+1,k-1) );
                        } else {
                            // dz = myhalf * (dz[i,j,k] + dz[i,j,k+1])
                            //    = myhalf * (z_nd_face[i,j,k+1] - z_nd_face[i,j,k-1])
                            dzInv = amrex::Real(8.0) / (
                                z_nd_arr(i  ,j  ,k+1) - z_nd_arr(i  ,j  ,k-1)
                              + z_nd_arr(i+1,j  ,k+1) - z_nd_arr(i+1,j  ,k-1)
                              + z_nd_arr(i  ,j+1,k+1) - z_nd_arr(i  ,j+1,k-1)
                              + z_nd_arr(i+1,j+1,k+1) - z_nd_arr(i+1,j+1,k-1) );
                        }
                    } else {
                        dzInv = dxInv[2];
                    }

                    Real dt_adv = static_cast<Real>(dt_advance);

                    Real dampcoef = (w_damping_const > 0) ? w_damping_const
                                  : w_damping_coeff / (dzInv * dt_adv * dt_adv);

                    Real rho_on_w_face = myhalf * ( cell_data(i,j,k,Rho_comp) + cell_data(i,j,k-1,Rho_comp) );
                    Real wmag = std::abs(rho_w(i,j,k) / rho_on_w_face);

                    // This is the dynamics timestep, not the slow or fast dt
                    Real cflw = wmag * dt_adv * dzInv;

                    if (cflw > cflw_lim) {
                        Real sgn_w = (rho_w(i,j,k) > 0) ? one : -one;
                        rho_w(i, j, k) -= rho_on_w_face * sgn_w * dampcoef * (cflw - cflw_lim) * dt_adv;
                        // Note: These prints are not immediately flushed to screen
#ifdef AMREX_USE_GPU
                        AMREX_DEVICE_PRINTF("t=%f w-damping applied at (%d,%d,%d) for w-CFL = %f > %f : %f --> %f\n",
                               old_time+dt_adv, i,j,k, cflw, cflw_lim, sgn_w*wmag, rho_w(i,j,k)/rho_on_w_face);
#else
                        char msg[256];
                        std::snprintf(msg, sizeof(msg),
                               "t=%f w-damping applied at (%d,%d,%d) for w-CFL = %f > %f : %f --> %f\n",
                               old_time+dt_adv, i,j,k, cflw, cflw_lim, sgn_w*wmag, rho_w(i,j,k)/rho_on_w_face);
                        tile_msgs->append(msg);
#endif
                    }
                });
            }
#ifndef AMREX_USE_GPU
            for (const auto& tile_msgs : w_damping_msgs) {
                if (!tile_msgs.empty()) { std::fputs(tile_msgs.c_str(), stdout); }
            }
#endif
        }

        // The coarse cells outside the x- and y- coarse/fine faces of the level above, at the end
        // of the substep (after the implicit solves of the last one); Svec_to_use holds the state
        // at the start of the stage when fast_step is 0, the only substep at which the record reads it
        if (cf_record_cells) {
            cf_fine_momentum_record(level, fast_step, n_sub, old_substep_time, new_substep_time,
                                    Svec_to_use[IntVars::cons], S_data[IntVars::cons], true);
        }

        apply_bcs(S_data, new_substep_time, ng_cons, ng_vel, fast_only=true, vel_and_mom_synced=false);
};
