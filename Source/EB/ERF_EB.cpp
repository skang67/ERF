/**
 * \file ERF_EB.cpp
 * \brief Implements EB factory construction and EB cell-flag connectivity fixes.
 */
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_WriteEBSurface.H>

#include <ERF_EBIFTerrain.H>
#include <ERF_ProbCommon.H>

#include <ERF.H>
#include <ERF_EB.H>

#include <AMReX.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFab.H>
#include <AMReX_MultiCutFab.H>
#include <AMReX_EBFArrayBox.H>
#include <AMReX_EB2.H>
#include <AMReX_EBToPVD.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Scan.H>

#include <string>

using namespace amrex;

namespace erf_detail_EB {

#ifdef AMREX_USE_GPU
int
fill_cut_cell_list (Box const& bx, Array4<EBCellFlag const> const& flag,
                    Dim3* grid_cut_cells)
{
    return Scan::PrefixSum<int>(
        bx.numPts(),
        [=] AMREX_GPU_DEVICE (Long offset) noexcept -> int
        {
            Dim3 const cell = bx.atOffset(offset).dim3();
            return flag(cell.x,cell.y,cell.z).isSingleValued();
        },
        [=] AMREX_GPU_DEVICE (Long offset, int cut_offset) noexcept
        {
            Dim3 const cell = bx.atOffset(offset).dim3();
            if (flag(cell.x,cell.y,cell.z).isSingleValued()) {
                grid_cut_cells[cut_offset] = cell;
            }
        },
        Scan::Type::exclusive, Scan::retSum);
}
#endif

} // namespace
using namespace erf_detail_EB;

eb_::~eb_ ()
{
    // if (m_factory) { m_factory.reset(nullptr); }
}

eb_::eb_ ( )
    : m_has_eb(0),
      m_support_level(EBSupport::full),
      m_write_eb_surface(0)
{ }

void
eb_::make_all_factories ([[maybe_unused]] int level,
                         Geometry            const& a_geom,
                         BoxArray            const& ba,
                         DistributionMapping const& dm,
                         EB2::Level const& a_eb_level,
                         [[maybe_unused]] bool cover_zero_area_faces)
{
#if USE_FC_FACTORY
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (!a_eb_level.hasFCData(idim)) {
            Abort("ERF: native face-centered EB data are unavailable at level " +
                  std::to_string(level) + ", direction " + std::to_string(idim) +
                  ". EB2::BuildFC() must successfully build data before factory construction.");
        }
    }
#endif

    Print() << "making EB factory\n";
    m_factory = std::make_unique<EBFArrayBoxFactory>(a_eb_level, a_geom, ba, dm,
        Vector<int>{nghost_basic(), nghost_volume(), nghost_full()}, m_support_level);

    // Correct cell connectivity
    eb_::set_connection_flags(m_factory.get());

#if USE_FC_FACTORY
    if (cover_zero_area_faces) {
        Print() << "covering staggered EB cells at faces with zero area fraction\n";
    }
    // Native AMReX FC factories (EB2::BuildFC called in initializeEB).
    { int const idim(0);
        Print() << "making EB staggered u-factory\n";
        m_u_factory_fc = std::make_unique<EBFArrayBoxFactory>(
            a_eb_level, a_geom, ba, dm,
            Vector<int>{nghost_basic(), nghost_volume(), nghost_full()},
            m_support_level, idim);
        eb_::mask_fc_from_cc(m_u_factory_fc.get(), m_factory.get(), idim, cover_zero_area_faces);
        eb_::set_connection_flags(m_u_factory_fc.get());
    }

    { int const idim(1);
        Print() << "making EB staggered v-factory\n";
        m_v_factory_fc = std::make_unique<EBFArrayBoxFactory>(
            a_eb_level, a_geom, ba, dm,
            Vector<int>{nghost_basic(), nghost_volume(), nghost_full()},
            m_support_level, idim);
        eb_::mask_fc_from_cc(m_v_factory_fc.get(), m_factory.get(), idim, cover_zero_area_faces);
        eb_::set_connection_flags(m_v_factory_fc.get());
    }

    { int const idim(2);
        Print() << "making EB staggered w-factory\n";
        m_w_factory_fc = std::make_unique<EBFArrayBoxFactory>(
            a_eb_level, a_geom, ba, dm,
            Vector<int>{nghost_basic(), nghost_volume(), nghost_full()},
            m_support_level, idim);
        eb_::mask_fc_from_cc(m_w_factory_fc.get(), m_factory.get(), idim, cover_zero_area_faces);
        eb_::set_connection_flags(m_w_factory_fc.get());
    }
#else
    // Original: eb_aux_ factories
    { int const idim(0);
        Print() << "making EB staggered u-factory\n";
        m_u_factory.define(level, idim, a_geom, ba, dm,
            Vector<int>{nghost_basic(), nghost_volume(), nghost_full()},
            m_factory.get());
    }

    { int const idim(1);
        Print() << "making EB staggered v-factory\n";
        m_v_factory.define(level, idim, a_geom, ba, dm,
            Vector<int>{nghost_basic(), nghost_volume(), nghost_full()},
            m_factory.get());
    }

    { int const idim(2);
        Print() << "making EB staggered w-factory\n";
        m_w_factory.define(level, idim, a_geom, ba, dm,
            Vector<int>{nghost_basic(), nghost_volume(), nghost_full()},
            m_factory.get());
    }
#endif

#if USE_FC_FACTORY
    build_cut_cell_lists(m_u_factory_fc->getMultiEBCellFlagFab(), m_u_cut_cells);
    build_cut_cell_lists(m_v_factory_fc->getMultiEBCellFlagFab(), m_v_cut_cells);
    build_cut_cell_lists(m_w_factory_fc->getMultiEBCellFlagFab(), m_w_cut_cells);
#else
    build_cut_cell_lists(m_u_factory.getMultiEBCellFlagFab(), m_u_cut_cells);
    build_cut_cell_lists(m_v_factory.getMultiEBCellFlagFab(), m_v_cut_cells);
    build_cut_cell_lists(m_w_factory.getMultiEBCellFlagFab(), m_w_cut_cells);
#endif
    Print() << "\nDone making EB factory at level = " << level << ".\n\n";

    // Compute per-column first uncovered w-face index (m_k_terrain), for each grid.
    // For terrain-only EB, covered z-faces are contiguous from the bottom.
    // m_k_terrain(i,j,0) = first k in [lo.z, hi.z+1] of the grid where flag_w is NOT covered,
    // so it is lo.z when the terrain lies below the grid (grids split in z) and ghost faces
    // are never used. If every face of the column in the grid is covered, sentinel = domain_hi_z + 2.
    {
        // Build a 2D (x,y) BoxArray from the cell-centered BA collapsed in z
        BoxArray ba2d = ba;
        ba2d.enclosedCells();  // ensure cell-centered
        BoxList bl2d;
        for (int idx = 0; idx < ba2d.size(); ++idx) {
            Box bx2d = ba2d[idx];
            bx2d.setRange(2, 0);  // flatten to k=0
            bl2d.push_back(bx2d);
        }
        BoxArray ba_flat(std::move(bl2d));

        m_k_terrain.define(ba_flat, dm, 1, 0);

        const int domhi_z = a_geom.Domain().bigEnd(2);
        const int sentinel = domhi_z + 2;

        // w-face flags of whichever factory is active (native FC or eb_aux_)
        const FabArray<EBCellFlagFab>& wflags = get_w_const_factory()->getMultiEBCellFlagFab();

        for (MFIter mfi(m_k_terrain, false); mfi.isValid(); ++mfi) {
            const Box& bx2 = mfi.validbox();
            const auto& k_terr = m_k_terrain.array(mfi);
            const auto& flag_w = wflags[mfi].const_array();

            // z-faces of this grid only (valid region, no ghost faces)
            const Box& vbox = ba2d[mfi.index()];
            const int klo = vbox.smallEnd(2);
            const int khi = vbox.bigEnd(2) + 1;

            ParallelFor(bx2, [=] AMREX_GPU_DEVICE (int i, int j, int) noexcept
            {
                int k_first = sentinel;
                for (int k = klo; k <= khi; ++k) {
                    if (!flag_w(i,j,k).isCovered()) {
                        k_first = k;
                        break;
                    }
                }
                k_terr(i,j,0) = k_first;
            });
        }
        // Print() << "Computed k_terrain (per-column first uncovered w-face)\n";
    }
}

void
eb_::clear_factories ()
{
    m_factory.reset();
#if USE_FC_FACTORY
    m_u_factory_fc.reset();
    m_v_factory_fc.reset();
    m_w_factory_fc.reset();
#else
    m_u_factory.clear();
    m_v_factory.clear();
    m_w_factory.clear();
#endif
    m_u_cut_cells.clear();
    m_v_cut_cells.clear();
    m_w_cut_cells.clear();
}

void
eb_::make_cc_factory ([[maybe_unused]] int level,
                        Geometry            const& a_geom,
                        BoxArray            const& ba,
                        DistributionMapping const& dm,
                        EB2::Level const& a_eb_level)
{
    Print() << "making EB factory\n";
    m_factory = std::make_unique<EBFArrayBoxFactory>(a_eb_level, a_geom, ba, dm,
        Vector<int>{nghost_basic(), nghost_volume(), nghost_full()}, m_support_level);

    // Correct cell connectivity
    eb_::set_connection_flags(m_factory.get());

    m_u_cut_cells.clear();
    m_v_cut_cells.clear();
    m_w_cut_cells.clear();

    Print() << "\nDone making EB factory at level " << level << ".\n\n";
}

void
eb_::build_cut_cell_lists (FabArray<EBCellFlagFab> const& flags,
                           Vector<CutCellList>& cut_cells)
{
    BL_PROFILE("eb_::build_cut_cell_lists()");

    cut_cells.clear();
    cut_cells.resize(flags.boxArray().size());

#ifdef AMREX_USE_GPU
    for (MFIter mfi(flags, false); mfi.isValid(); ++mfi) {
        Box const& bx = mfi.validbox();
        if (flags[mfi].getType(bx) != FabType::singlevalued) {
            continue;
        }

        Array4<EBCellFlag const> const& flag = flags.const_array(mfi);
        Long const num_candidates = bx.numPts();
        CutCellList grid_cut_cells(num_candidates);
        Dim3* const grid_cut_cells_ptr = grid_cut_cells.data();

        int const num_cut_cells = fill_cut_cell_list(bx, flag, grid_cut_cells_ptr);

        grid_cut_cells.resize(num_cut_cells);
        grid_cut_cells.shrink_to_fit();
        cut_cells[mfi.index()] = std::move(grid_cut_cells);
    }
#else
    amrex::ignore_unused(flags);
#endif
}

/**
 * \brief Reset cell flags to disconnect cells with zero volume fraction.
 *
 * The factory EBCellFlagFab data are updated through a non-const reference.
 */
void
eb_::set_connection_flags (EBFArrayBoxFactory* factory)
{
    // Get non-const reference to EBCellFlagFab FabArray
    FabArray<EBCellFlagFab>& cellflag = getNonConstEBCellFlags(*factory);

    const MultiFab& volfrac = factory->getVolFrac();

    for (MFIter mfi(cellflag, false); mfi.isValid(); ++mfi) {
        const Box& bx = mfi.validbox();
        const Box gbx = amrex::grow(bx, cellflag.nGrow()-1); // Leave one cell layer

        Array4<EBCellFlag> const& flag = cellflag.array(mfi);
        Array4<Real const> const& vfrac = volfrac.const_array(mfi);

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            for(int kk(-1); kk<=1; kk++) {
            for(int jj(-1); jj<=1; jj++) {
            for(int ii(-1); ii<=1; ii++)
            {
                if (vfrac(i+ii,j+jj,k+kk) == zero) {
                    flag(i,j,k).setDisconnected(ii,jj,kk);
                }
            }}}
        });

        ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            if (vfrac(i,j,k)==zero) {
                flag(i,j,k).setCovered();
            }
        });

    }
}

/**
 * \brief Mask FC faces as covered when both neighboring CC cells are covered.
 *
 * For each face in the FC factory, if BOTH neighboring cell-centered cells
 * are marked as covered, this function sets the FC face's volume fraction to zero
 * and marks it as covered. This maintains consistency between CC and FC EB representations.
 * If cover_zero_area_faces, faces with zero CC area fraction are covered too.
 */
void
eb_::mask_fc_from_cc (EBFArrayBoxFactory* fc_factory,
                      const EBFArrayBoxFactory* cc_factory,
                      int idim,
                      bool cover_zero_area_faces)
{

    FabArray<EBCellFlagFab>& fc_cellflag = getNonConstEBCellFlags(*fc_factory);
    MultiFab& fc_volfrac = getNonConstVolFrac(*fc_factory);
    const FabArray<EBCellFlagFab>& cc_cellflag = cc_factory->getMultiEBCellFlagFab();
    const auto cc_afrac = cc_factory->getAreaFrac();

    for (MFIter mfi(fc_cellflag, false); mfi.isValid(); ++mfi) {
        const Box face_box = mfi.nodaltilebox(idim);
        const Box gbx = amrex::grow(face_box, fc_cellflag.nGrow()-1);

        Array4<EBCellFlag> const& fc_flag = fc_cellflag.array(mfi);
        Array4<Real> const& fc_vfrac = fc_volfrac.array(mfi);
        Array4<EBCellFlag const> const& cc_flag = cc_cellflag.const_array(mfi);

        if (cover_zero_area_faces && cc_cellflag[mfi].getType() == FabType::singlevalued) {
            Array4<Real const> const& ap = cc_afrac[idim]->const_array(mfi);
            const Box abx = gbx & (*cc_afrac[idim])[mfi].box();
            ParallelFor(abx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (ap(i,j,k) == Real(0.0)) {
                    fc_vfrac(i,j,k) = Real(0.0);
                    fc_flag(i,j,k).setCovered();
                }
            });
        }

        if (idim == 0) {
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (cc_flag(i-1,j,k).isCovered() && cc_flag(i,j,k).isCovered()) {
                    fc_vfrac(i,j,k) = Real(0.0);
                    fc_flag(i,j,k).setCovered();
                }
            });
        } else if (idim == 1) {
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (cc_flag(i,j-1,k).isCovered() && cc_flag(i,j,k).isCovered()) {
                    fc_vfrac(i,j,k) = Real(0.0);
                    fc_flag(i,j,k).setCovered();
                }
            });
        } else if (idim == 2) {
            ParallelFor(gbx, [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept {
                if (cc_flag(i,j,k-1).isCovered() && cc_flag(i,j,k).isCovered()) {
                    fc_vfrac(i,j,k) = Real(0.0);
                    fc_flag(i,j,k).setCovered();
                }
            });
        }
    }
}
