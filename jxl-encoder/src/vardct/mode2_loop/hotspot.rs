// Copyright (c) Imazen LLC.
// Licensed under AGPL-3.0-or-later. Commercial licenses at https://www.imazen.io/pricing

//! Closed conflict-component partitioning and surgical single-term hotspot rollback for Mode 2.

use alloc::vec;
use alloc::vec::Vec;

use super::super::ac_context::BlockCtxMap;
use super::super::ac_strategy::AcStrategyMap;
use super::super::ac_trellis::AnsCostTable;
use super::super::chroma_from_luma::CflMap;
use super::super::encoder::VarDctEncoder;
use super::super::epf;
use super::super::frame::DistanceParams;
use super::super::rdo_oracle::IqaObjective;
use super::super::reconstruct::{
    gab_smooth_visible, normalize_metric_rgb, reconstruct_xyb, xyb_to_linear_rgb_planar,
};
use super::super::ssim2_adjoint::DcEntropyModel;
use super::super::transform::TransformOutput;
use super::super::tuning_policy::Ssim2TuneKnobs;
use super::crop::{
    apply_dc_quant_pass, clone_acs, exact_custom_dequant_header_bits, rebuild_entropy_models,
};
use crate::error::Result;

/// tile partitions (`saved_acs` and `cand_acs`), so restoring any subset of components
/// from `saved_*` into `cand_*` is guaranteed to leave a valid, non-overlapping `AcStrategyMap`.
pub(super) fn build_layout_conflict_components(
    saved_acs: &AcStrategyMap,
    cand_acs: &AcStrategyMap,
    saved_qf: &[u8],
    cand_qf: &[u8],
    xsize_blocks: usize,
    ysize_blocks: usize,
) -> Vec<Vec<(usize, usize)>> {
    let n = xsize_blocks * ysize_blocks;
    let build_owners = |acs: &AcStrategyMap| -> Vec<(usize, usize)> {
        let mut own = vec![(0usize, 0usize); n];
        for by in 0..ysize_blocks {
            for bx in 0..xsize_blocks {
                if !acs.is_first(bx, by) {
                    continue;
                }
                let cx = acs.covered_blocks_x(bx, by);
                let cy = acs.covered_blocks_y(bx, by);
                for dy in 0..cy {
                    for dx in 0..cx {
                        let ix = bx + dx;
                        let iy = by + dy;
                        if ix < xsize_blocks && iy < ysize_blocks {
                            own[iy * xsize_blocks + ix] = (bx, by);
                        }
                    }
                }
            }
        }
        own
    };
    let own_s = build_owners(saved_acs);
    let own_c = build_owners(cand_acs);

    let mut visited = vec![false; n];
    let mut queue: Vec<(usize, usize)> = Vec::new();
    let mut comps: Vec<Vec<(usize, usize)>> = Vec::new();

    for by in 0..ysize_blocks {
        for bx in 0..xsize_blocks {
            let idx = by * xsize_blocks + bx;
            if visited[idx] {
                continue;
            }
            let diff = saved_acs.is_first(bx, by) != cand_acs.is_first(bx, by)
                || saved_acs.raw_strategy(bx, by) != cand_acs.raw_strategy(bx, by)
                || saved_qf[idx] != cand_qf[idx];
            if !diff {
                continue;
            }
            visited[idx] = true;
            queue.clear();
            queue.push((bx, by));
            let mut comp: Vec<(usize, usize)> = Vec::new();
            let mut head = 0usize;
            while head < queue.len() {
                let (ux, uy) = queue[head];
                head += 1;
                comp.push((ux, uy));
                let uidx = uy * xsize_blocks + ux;
                for (acs_ref, (ox, oy)) in [(saved_acs, own_s[uidx]), (cand_acs, own_c[uidx])] {
                    let cx = acs_ref.covered_blocks_x(ox, oy);
                    let cy = acs_ref.covered_blocks_y(ox, oy);
                    for dy in 0..cy {
                        for dx in 0..cx {
                            let nx = ox + dx;
                            let ny = oy + dy;
                            if nx < xsize_blocks && ny < ysize_blocks {
                                let nidx = ny * xsize_blocks + nx;
                                if !visited[nidx] {
                                    visited[nidx] = true;
                                    queue.push((nx, ny));
                                }
                            }
                        }
                    }
                }
            }
            comps.push(comp);
        }
    }
    comps
}

/// Restore a closed conflict component's blocks back to their pre-stage `saved_*` state.
#[allow(clippy::too_many_arguments)]
pub(super) fn restore_component_blocks(
    comp: &[(usize, usize)],
    saved_acs: &AcStrategyMap,
    saved_qf: &[u8],
    saved_qdc: &[Vec<Vec<i32>>; 3],
    saved_qac: &[Vec<Vec<[i32; 64]>>; 3],
    saved_nz: &[Vec<Vec<u8>>; 3],
    saved_rnz: &[Vec<Vec<u16>>; 3],
    saved_fdc: &[Vec<f32>; 3],
    acs: &mut AcStrategyMap,
    qf: &mut [u8],
    tout: &mut TransformOutput,
    xsize_blocks: usize,
) {
    // First restore tile strategy origins in `comp` (every block in `comp` is covered
    // by a `saved_acs.is_first` origin inside `comp` because `comp` is closed).
    for &(bx, by) in comp {
        if saved_acs.is_first(bx, by) {
            acs.set(bx, by, saved_acs.raw_strategy(bx, by));
        }
    }
    for &(bx, by) in comp {
        let idx = by * xsize_blocks + bx;
        qf[idx] = saved_qf[idx];
        for c in 0..3 {
            tout.quant_dc[c][by][bx] = saved_qdc[c][by][bx];
            tout.quant_ac[c][by][bx] = saved_qac[c][by][bx];
            tout.nzeros[c][by][bx] = saved_nz[c][by][bx];
            tout.raw_nzeros[c][by][bx] = saved_rnz[c][by][bx];
            tout.float_dc[c][idx] = saved_fdc[c][idx];
        }
    }
}

/// Reconstruct a full frame and score ONE external term's per-8x8-block distortion map
/// (used strictly during surgical hotspot rollback when a layout/DCT stage spikes `ba3` `L12`).
#[allow(clippy::too_many_arguments)]
pub(super) fn reconstruct_single_term_map(
    encoder: &VarDctEncoder,
    obj: &mut IqaObjective,
    term_idx: usize,
    params: &DistanceParams,
    qf: &[u8],
    cfl: &CflMap,
    acs: &AcStrategyMap,
    qdc: &[Vec<Vec<i32>>; 3],
    qac: &[Vec<Vec<[i32; 64]>>; 3],
    sharp: &[u8],
    patches_data: Option<&super::super::patches::PatchesData>,
    splines_data: Option<&super::super::splines::SplinesData>,
    width: usize,
    height: usize,
    padded_width: usize,
    padded_height: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    out_map: &mut [f32],
) -> Result<f64> {
    let dc_smooth =
        params.dc_adaptive_smoothing(encoder.resolved_improvements.dc_adaptive_smoothing);
    let mut planes = reconstruct_xyb(
        qdc,
        qac,
        params,
        qf,
        cfl,
        acs,
        xsize_blocks,
        ysize_blocks,
        dc_smooth,
        encoder.profile.quant_weights_libjxl,
        encoder.profile.dct_pass_order_libjxl,
    );
    if encoder.enable_gaborish {
        gab_smooth_visible(&mut planes, padded_width, padded_height, width, height);
    }
    if params.epf_iters > 0 {
        epf::apply_epf_with_sigma(
            &mut planes,
            qf,
            sharp,
            params.scale,
            params.epf_iters,
            xsize_blocks,
            ysize_blocks,
            padded_width,
            padded_height,
            acs,
            (width, height),
            encoder.budget.as_ref(),
            params.epf_sigma,
        )?;
    }
    if let Some(pd) = patches_data {
        super::super::patches::add_patches(&mut planes, padded_width, pd, encoder.distance);
    }
    if let Some(sd) = splines_data {
        super::super::splines::add_splines(&mut planes, padded_width, width, height, sd);
    }
    let padded_n = padded_width * padded_height;
    let _recon_guard = crate::budget::MemoryBudget::reserve_opt(
        encoder.budget.as_ref(),
        (padded_n as u64).saturating_mul(12),
    )?;
    let mut recon_r = crate::budget::vec_f32_zeroed_fallible(true, padded_n)?;
    let mut recon_g = crate::budget::vec_f32_zeroed_fallible(true, padded_n)?;
    let mut recon_b = crate::budget::vec_f32_zeroed_fallible(true, padded_n)?;
    xyb_to_linear_rgb_planar(
        &planes[0],
        &planes[1],
        &planes[2],
        &mut recon_r,
        &mut recon_g,
        &mut recon_b,
        padded_n,
    );
    normalize_metric_rgb(
        [&mut recon_r, &mut recon_g, &mut recon_b],
        width,
        height,
        padded_width,
        encoder.intensity_target,
    );
    drop(planes);
    Ok(obj.score_term_block_map(
        term_idx,
        [&recon_r, &recon_g, &recon_b],
        padded_width,
        width,
        height,
        xsize_blocks,
        ysize_blocks,
        out_map,
    ))
}

/// Surgical hotspot rollback for batch transform-layout stages (`[M2:layout]`, `[M2:dct64]`,
/// `[M2:dct128]`): when a batch of crop-accepted tile moves trips or regresses a full-frame
/// tail-sensitive term (notably canonical Butteraugli `pnorm_3 = mean(L3, L6, L12)` spiking on
/// 1–10 outlier tiles), compute the exact per-block delta map of the culprit term, rank closed
/// conflict components by their `L12`/peak spike `(cand - base)_+ * cand^3`, and progressively
/// roll back ONLY the top-K worst components instead of throwing away hundreds of good wins.
///
/// Returns `(accepted, final_losses, final_bits, final_dr, final_net, rolled_back, total_comps)`.
#[allow(clippy::too_many_arguments)]
pub(super) fn surgical_hotspot_prune<F>(
    encoder: &VarDctEncoder,
    obj: &mut IqaObjective,
    params: &DistanceParams,
    cfl_map: &CflMap,
    cur_sharp: &[u8],
    patches_data: Option<&super::super::patches::PatchesData>,
    splines_data: Option<&super::super::splines::SplinesData>,
    knobs: &Ssim2TuneKnobs,
    active_dc_knobs: &Ssim2TuneKnobs,
    width: usize,
    height: usize,
    padded_width: usize,
    padded_height: usize,
    xsize_blocks: usize,
    ysize_blocks: usize,
    saved_acs: &AcStrategyMap,
    saved_qf: &[u8],
    saved_qdc: &[Vec<Vec<i32>>; 3],
    saved_qac: &[Vec<Vec<[i32; 64]>>; 3],
    saved_nz: &[Vec<Vec<u8>>; 3],
    saved_rnz: &[Vec<Vec<u16>>; 3],
    saved_fdc: &[Vec<f32>; 3],
    ac_strategy: &mut AcStrategyMap,
    quant_field: &mut [u8],
    transform_out: &mut TransformOutput,
    bcm: &mut BlockCtxMap,
    custom_orders: &mut Option<Vec<Vec<Vec<u32>>>>,
    used_orders: &mut u32,
    ans_cost: &mut AnsCostTable,
    dc_emp: &mut DcEntropyModel,
    combined_block_map: &mut [f32],
    cur_losses: &[f64],
    cur_bits: f64,
    pre_cdt_hdr_bits: f64,
    init_losses: Vec<f64>,
    init_bits: f64,
    init_dr: f64,
    init_ok: bool,
    init_net: f64,
    eval_full_fn: &mut F,
) -> Result<(bool, Vec<f64>, f64, f64, f64, usize, usize)>
where
    F: FnMut(
        &mut IqaObjective,
        &DistanceParams,
        &[u8],
        &CflMap,
        &AcStrategyMap,
        &TransformOutput,
        &[u8],
        &BlockCtxMap,
        Option<&[Vec<Vec<u32>>]>,
        u32,
        &AnsCostTable,
        &DcEntropyModel,
        bool,
        &mut [f32],
    ) -> Result<(Vec<f64>, f64)>,
{
    let worst = obj.worst_full_term(cur_losses, &init_losses, init_dr);
    let should_prune = match worst {
        Some((_, wnet, tripped)) => !init_ok || tripped || wnet < -0.25,
        None => false,
    };
    if !should_prune {
        return Ok((init_ok, init_losses, init_bits, init_dr, init_net, 0, 0));
    }
    let Some((term_idx, _, _)) = worst else {
        return Ok((init_ok, init_losses, init_bits, init_dr, init_net, 0, 0));
    };

    let comps = build_layout_conflict_components(
        saved_acs,
        ac_strategy,
        saved_qf,
        quant_field,
        xsize_blocks,
        ysize_blocks,
    );
    let total_comps = comps.len();
    if total_comps < 2 {
        return Ok((
            init_ok,
            init_losses,
            init_bits,
            init_dr,
            init_net,
            0,
            total_comps,
        ));
    }

    let n_blocks = xsize_blocks * ysize_blocks;
    let mut base_map = vec![0.0f32; n_blocks];
    let mut cand_map = vec![0.0f32; n_blocks];
    let _ = reconstruct_single_term_map(
        encoder,
        obj,
        term_idx,
        params,
        saved_qf,
        cfl_map,
        saved_acs,
        saved_qdc,
        saved_qac,
        cur_sharp,
        patches_data,
        splines_data,
        width,
        height,
        padded_width,
        padded_height,
        xsize_blocks,
        ysize_blocks,
        &mut base_map,
    )?;
    let _ = reconstruct_single_term_map(
        encoder,
        obj,
        term_idx,
        params,
        quant_field,
        cfl_map,
        ac_strategy,
        &transform_out.quant_dc,
        &transform_out.quant_ac,
        cur_sharp,
        patches_data,
        splines_data,
        width,
        height,
        padded_width,
        padded_height,
        xsize_blocks,
        ysize_blocks,
        &mut cand_map,
    )?;

    // Score each changed conflict component by its tail-weighted exact error spike
    // `(cand - base)_+ * cand^3` so localized L6/L12/max spikes rank #1, #2, #3.
    let mut ranked: Vec<(usize, f64)> = comps
        .iter()
        .enumerate()
        .filter_map(|(ci, comp)| {
            let mut max_spike = 0.0f64;
            for &(bx, by) in comp {
                let idx = by * xsize_blocks + bx;
                let b = f64::from(base_map[idx]).max(0.0);
                let c = f64::from(cand_map[idx]).max(0.0);
                if c > b {
                    let s = (c - b) * c.powi(3);
                    if s > max_spike {
                        max_spike = s;
                    }
                }
            }
            if max_spike > 0.0 {
                Some((ci, max_spike))
            } else {
                None
            }
        })
        .collect();
    if ranked.is_empty() {
        return Ok((
            init_ok,
            init_losses,
            init_bits,
            init_dr,
            init_net,
            0,
            total_comps,
        ));
    }
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    let n_pos = ranked.len().min(total_comps.saturating_sub(1));
    if n_pos == 0 {
        return Ok((
            init_ok,
            init_losses,
            init_bits,
            init_dr,
            init_net,
            0,
            total_comps,
        ));
    }
    let raw_ks: &[usize] = if n_pos <= 16 {
        &[1, 2, 4, 8, 12, 16]
    } else {
        &[2, 6, 16, 40, 100, 220]
    };
    let mut k_sched: Vec<usize> = Vec::with_capacity(8);
    for &k in raw_ks {
        let kc = k.min(n_pos);
        if kc > 0 && kc < total_comps && !k_sched.contains(&kc) {
            k_sched.push(kc);
        }
    }
    let half_pos = (n_pos / 2).clamp(1, total_comps.saturating_sub(1));
    if n_pos > 16 && half_pos > *k_sched.last().unwrap_or(&0) && half_pos <= 400 {
        k_sched.push(half_pos);
    }
    if k_sched.is_empty() {
        return Ok((
            init_ok,
            init_losses,
            init_bits,
            init_dr,
            init_net,
            0,
            total_comps,
        ));
    }

    // Save the unpruned candidate once so we can reconstruct the winning `best_k` cleanly.
    let cand_acs = clone_acs(ac_strategy, xsize_blocks, ysize_blocks);
    let cand_qf = quant_field.to_vec();
    let cand_qdc = transform_out.quant_dc.clone();
    let cand_qac = transform_out.quant_ac.clone();
    let cand_nz = transform_out.nzeros.clone();
    let cand_rnz = transform_out.raw_nzeros.clone();
    let cand_fdc = transform_out.float_dc.clone();

    let mut best_ok = init_ok;
    let mut best_net = if init_ok { init_net } else { f64::NEG_INFINITY };
    let mut best_losses = init_losses;
    let mut best_bits = init_bits;
    let mut best_dr = init_dr;
    let mut best_k = 0usize;

    let mut prev_k = 0usize;
    for &k in &k_sched {
        for &(ci, _) in &ranked[prev_k..k] {
            restore_component_blocks(
                &comps[ci],
                saved_acs,
                saved_qf,
                saved_qdc,
                saved_qac,
                saved_nz,
                saved_rnz,
                saved_fdc,
                ac_strategy,
                quant_field,
                transform_out,
                xsize_blocks,
            );
        }
        prev_k = k;

        apply_dc_quant_pass(
            encoder,
            params,
            transform_out,
            xsize_blocks,
            ysize_blocks,
            active_dc_knobs,
        );
        let (nbcm, nco, nuo, nac, ndc) = rebuild_entropy_models(
            encoder,
            transform_out,
            ac_strategy,
            quant_field,
            params,
            xsize_blocks,
            ysize_blocks,
            knobs,
        )?;
        let (nl, nb) = eval_full_fn(
            obj,
            params,
            quant_field,
            cfl_map,
            ac_strategy,
            transform_out,
            cur_sharp,
            &nbcm,
            nco.as_deref(),
            nuo,
            &nac,
            &ndc,
            false,
            combined_block_map,
        )?;
        let post_hdr =
            exact_custom_dequant_header_bits(params.custom_dequant.as_deref(), ac_strategy);
        let eff_nb = (nb + (post_hdr - pre_cdt_hdr_bits)).max(1.0);
        let dr = 100.0 * (eff_nb / cur_bits.max(1.0)).ln();
        let (ok_k, net_k) = obj.eval_move(cur_losses, &nl, dr);
        if ok_k && net_k > best_net {
            best_ok = true;
            best_net = net_k;
            best_losses = nl;
            best_bits = nb;
            best_dr = dr;
            best_k = k;
        } else if best_ok && (!ok_k || net_k < best_net - 0.20) {
            break;
        }
    }

    if best_ok {
        // Restore exact winning state (0..best_k rolled back from unpruned candidate).
        *ac_strategy = cand_acs;
        quant_field.copy_from_slice(&cand_qf);
        transform_out.quant_dc = cand_qdc;
        transform_out.quant_ac = cand_qac;
        transform_out.nzeros = cand_nz;
        transform_out.raw_nzeros = cand_rnz;
        transform_out.float_dc = cand_fdc;
        for &(ci, _) in &ranked[..best_k] {
            restore_component_blocks(
                &comps[ci],
                saved_acs,
                saved_qf,
                saved_qdc,
                saved_qac,
                saved_nz,
                saved_rnz,
                saved_fdc,
                ac_strategy,
                quant_field,
                transform_out,
                xsize_blocks,
            );
        }
        apply_dc_quant_pass(
            encoder,
            params,
            transform_out,
            xsize_blocks,
            ysize_blocks,
            active_dc_knobs,
        );
        let (nbcm, nco, nuo, nac, ndc) = rebuild_entropy_models(
            encoder,
            transform_out,
            ac_strategy,
            quant_field,
            params,
            xsize_blocks,
            ysize_blocks,
            knobs,
        )?;
        *bcm = nbcm;
        *custom_orders = nco;
        *used_orders = nuo;
        *ans_cost = nac;
        *dc_emp = ndc;
    }

    Ok((
        best_ok,
        best_losses,
        best_bits,
        best_dr,
        if best_ok { best_net } else { init_net },
        best_k,
        total_comps,
    ))
}
