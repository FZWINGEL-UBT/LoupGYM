"""Generate a water-only WS specialization from a read-only LoupMD-fasttiers snapshot.

Training and FD use the unmodified native engine with Cm=1. WS receives an
exact zero-extension to its 2-column L1/HMMA ABI. A structurally zero second
Wss column selects PACK16 at table construction (not a per-edge mask).
"""
from pathlib import Path
import hashlib
import shutil


def load(name, digest):
    p = Path('engine/loupt') / name
    data = p.read_text()
    if hashlib.sha256(data.encode()).hexdigest() != digest:
        raise ValueError(f'wrong engine revision: {p}')
    return data.splitlines(keepends=True)


def specialize(src, begin, end, edits):
    body = src[begin-1:end]
    for (a, b), repl in sorted(edits.items(), reverse=True):
        assert begin <= a <= b <= end
        body[a-begin:b-begin+1] = [repl+'\n']
    return ''.join(body).replace('k_ws_b2r_', 'k_i6_')


ws = load('loupt_ws.cuh', 'b591914839c101b69b75f9f8d05e092a901542e93aef16ee3b5f5d4596115346')
main = load('loupt.cu', '70feeacb6d391b35bdec804c43d56416570cf93668555f9d1a3cadd62d697904')
md = load('loupt_ws_md.cuh', 'd38be82ec0655b191181647e8e4c5aaa037d10426ce7d65e86552185d8e159f0')
# The fourth spline (p-p radial anisotropy) shares one 128-bit transaction
# with q-q. The only other transaction carries q-p and transverse p-p.
gather = specialize(ws, 2314, 2649, {
    (2343,2343): '', (2368,2368): '', (2421,2421): '', (2439,2439): '',
    (2442,2442): '                const float hd2 = f01.y;',
    (2596,2597): '                sO0[la] = make_float4(ph[0], Ez[0], Ex[0], Ey[0]);',
})
gather = gather.replace('reinterpret_cast<float*>(b2r_f_out + (size_t)Np)[ia] = sO1[wl].x;', '{}')
atom = specialize(ws, 2731, 4446, {
    (2853,2854): '            ph[0] = f0.x; ph[1] = 0.f; Ex[0] = f0.z; Ey[0] = f0.w; Ez[0] = f0.y;',
    (4327,4331): '''            rbar_q_out[i] = make_uint4(pk_h2(qi[0], bphi[0]), pk_h2(pix[0], piy[0]),
                                       pk_h2(piz[0], bEx[0]), pk_h2(bEy[0], bEz[0]));
            dsend_dir_out[i] = make_float4(dq_dir[0], dp_dirx[0], dp_diry[0], dp_dirz[0]);''',
})
# Directed species blocks need distinct i<-j and j<-i evaluations. Retain
# both Jacobians, including differentiation of p dot displacement itself.
bwd = specialize(ws, 4448, 5413, {
    (4526,4526): '',
    (4571,4576): '''            float qi0, pix, piy, piz, bp0, bEx, bEy, bEz;
            unp_h2(rq.x, qi0, bp0); unp_h2(rq.y, pix, piy);
            unp_h2(rq.z, piz, bEx); unp_h2(rq.w, bEy, bEz);
            sIq[la] = make_float4(qi0, 0.f, bp0, 0.f);''',
    (4962,4988): '''                float qj, pjx, pjy, pjz, bpj, bEjx, bEjy, bEjz;
                unp_h2(rqj.x, qj, bpj); unp_h2(rqj.y, pjx, pjy);
                unp_h2(rqj.z, pjz, bEjx); unp_h2(rqj.w, bEjy, bEjz);
                const float4 iq = sIq[la], ip = sIp0[la], ib = sIp1[la];
                float2 a, da, b, db;
                ws_sp2_vd(ld01(), f, a, da);
                ws_sp2_vd(ld23(), f, b, db);
                k_rad = da.x * (iq.z * qj);
                acc_dip_ij(b.x, db.x, b.y, db.y, a.y, da.y, qj, iq.z, pjx, pjy, pjz, ib.x, ib.y, ib.z);
                if (sp_dir) {
                    ws_sp2_vd(__ldg(W.b2rtab16_01 + tidx_ji), f, a, da);
                    ws_sp2_vd(__ldg(W.b2rtab16_23 + tidx_ji), f, b, db);
                }
                k_rad = fmaf(da.x, bpj * iq.x, k_rad);
                qb[0] = fmaf(a.x, bpj, qb[0]);
                acc_dip_ji(0, b.x, db.x, b.y, db.y, a.y, da.y, iq.x, bpj, ip.x, ip.y, ip.z, bEjx, bEjy, bEjz);''',
    (5348,5350): '''            const float4 dd0 = __ldg(dsend_dir + i);
            qb[0] += dd0.x; pbx[0] += dd0.y; pby[0] += dd0.z; pbz[0] += dd0.w;''',
})
# Compile both variants into the same TU. Keep original WS implementation
# for PACK20; no changes to L1, ZBL, periodic lists or graph orchestration.
launch = '''
void ws_launch_l2_fwd(const WsLaunchCtx& x) {
    if (x.W.l1_eqgate) k_ws_eqgate_fwd<32,true><<<x.b64,64,0,x.st>>>(
        x.Np,x.blkz,x.perm,x.Hh,x.W,x.send_q,x.send_vz,x.Vr);
    float* eg = x.fuse_eg ? x.Eg : nullptr;
    if (x.W.b2rtab16_u2) {
        k_ws_b2r_gather_f16<2,1,128,true,0,2><<<x.b32,256,0,x.st>>>(
            x.Np,x.blkz,x.perm,x.b2p_row,x.b2p_il,x.W.pos_s,x.W.sh,x.send_q,x.send_vz,nullptr,x.W,x.b2r_f);
        auto head = [&](auto h, auto sw) {
            k_ws_b2r_atom_f16<2,1,32,decltype(h)::value,decltype(sw)::value,true><<<x.b128,128,0,x.st>>>(
                x.Np,x.blkz,x.perm,x.b2r_f,x.send_q,x.send_vz,nullptr,x.Vr,x.Hh,
                x.sws,x.ezs,x.e0z,x.W,x.Eml,eg,x.dHh,x.rbar_q,x.rbar_z,x.dsend_dir,x.dVr);
        };
        auto select = [&](auto h) {
            if (x.has_sw) head(h, std::true_type{});
            else head(h, std::false_type{});
        };
        if (x.H2 == 16) select(std::integral_constant<int,16>{});
        else if (x.H2 == 8) select(std::integral_constant<int,8>{});
        else select(std::integral_constant<int,0>{});
    }
}
void ws_launch_l2_bwd_unfused(const WsLaunchCtx& x) {
    float* eg = x.fuse_eg ? x.Eg : nullptr;
    if (x.W.b2rtab16_u2) {
        if (x.has_sw) {
            k_ws_b2r_bwd_f16<2,1,128,true,true,2,true><<<x.b32,256,0,x.st>>>(
                x.Np,x.blkz,x.perm,x.b2p_row,x.b2p_il,x.W.pos_s,x.W.sh,x.send_q,x.send_vz,
                x.rbar_q,x.rbar_z,x.dsend_dir,x.W.ttab16_128,x.Fzs,x.W,x.et,eg,x.dsend_q,x.dsend_vz,nullptr,x.Fs);
        } else {
            k_ws_b2r_bwd_f16<2,1,128,false,true,2,true><<<x.b32,256,0,x.st>>>(
                x.Np,x.blkz,x.perm,x.b2p_row,x.b2p_il,x.W.pos_s,x.W.sh,x.send_q,x.send_vz,
                x.rbar_q,x.rbar_z,x.dsend_dir,x.W.ttab16_128,x.Fzs,x.W,x.et,eg,x.dsend_q,x.dsend_vz,nullptr,x.Fs);
        }
    }
}
'''
for body in launch.split('if (x.W.b2rtab16_u2) {')[1:]:
    code = body.split('\n    }\n}')[0]
    launch = launch.replace(code+'\n    }\n}', code+'\n    } else {' + code.replace('k_ws_b2r_', 'k_i6_')+'\n    }\n}')
root = Path('build')
shutil.copytree('engine/loupt', root/'loupt', dirs_exist_ok=True)
shutil.copytree('engine/lrsk', root/'lrsk', dirs_exist_ok=True)
shutil.copyfile('pareto/sto/paired.cu', root/'pair.cu')
(root/'pair.cu').write_text((root/'pair.cu').read_text().replace('../loupt/', 'loupt/'))
(root/'l2.cu').write_text('#include "loupt_ws.cuh"\nnamespace loupt { namespace ws {\n'+gather+atom+bwd+launch+'}}\n')
main[5350] = '''            if (!(S == 2 && b2r && Cm == 2 && Cv == 1 && Cq == 0 && H == 32 && (H2 == 0 || H2 == 8 || H2 == 16) &&
                    o.b2r_sp && o.b2r_x && !o.b2r_efg && !o.b2r_t3 && !o.b2r_vr && !o.l2_rv && !o.l2_rq &&
                    !o.b2r_rband && o.b2r_iter == 1 && !o.l2_skip && o.L == 2 && std::fabs(o.tail_rc - b2r_rc) < 1e-6))
                die("I6 WS supports only 2q1p water and its rank-one subspace");
            bool narrow = true;
            for (int n=0; n<nb2*Sp2; ++n) narrow &= (wss[2*n+1] == 0.f);
            std::printf("I6_WS PACK%d directed=%d rc1=%.4f rc2=%.4f H2=%d eqg=%d\\n", narrow ? 16 : 20, o.b2r_sp==2, o.rc1, o.rc2, H2, o.l1_eqgate);
            pack_pair_tab(0, narrow ? 4 : 1, db2rtab16_01);
'''
main[5354] = '                if (!narrow) pack_single_tab(Cm + 2, db2rtab16_u2);\n'
main[5912] += '        if (!b2r_fuse_tail || tail_diff_b2r) die("I6 needs fused same-cutoff pair tail");\n'
(root/'loupt/loupt.cu').write_text(''.join(main))
# Sampling is opt-in and never enabled during timings.
md[2640] = '''    if (const char* every = std::getenv("I6_SAMPLE")) {
        const int stride = std::atoi(every);
        if (stride <= 0) std::abort();
        for (int done=0; done<nsteps;) {
            const int chunk = std::min(stride, nsteps-done);
            run_nve_steps(chunk, n_outer, n_l2, n_l1);
            done += chunk;
            double p,k,t;
            eval_etot(p,k,t);
            std::printf("I6_NVE %d %.10f %.6f\\n", done, (p+k-etot0)*1000.0/N, t);
        }
    } else run_nve_steps(nsteps, n_outer, n_l2, n_l1);
'''
assert 'run_nve_steps(nsteps' in ''.join(md) and ''.join(md).count('run_nve_steps(nsteps') == 1
(root/'loupt/loupt_ws_md.cuh').write_text(''.join(md))
