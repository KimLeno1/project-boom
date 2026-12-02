// GooseGrad 0.1.0 — numerical gradient tests for every differentiable op.
// Every expected value is hand-calculated in the comment beside it.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";

fn close(a: f32, b: f32, eps: f32) -> bool {
    let d = if a > b { a - b } else { b - a };
    return d <= eps;
}

fn get_grad(g: u64, node: u64, buf: f32[:]) -> i32 {
    var h: u64 = 0;
    let st = goose_grad::gg_node_grad(g, node, h);
    if st != goose_grad::SUCCESS { return st; }
    if h == 0 { return -1; }
    var w: u64 = 0;
    return goose_tensor::ga_tensor_copy_f32(h, buf, w);
}

fn mk(data: const f32[:], shape: const i64[:]) -> u64 {
    var h: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, h) == goose_tensor::SUCCESS);
    return h;
}

fn expect3(v: f32[:], e0: f32, e1: f32, e2: f32, eps: f32) -> bool {
    return close(v[0], e0, eps) && close(v[1], e1, eps) && close(v[2], e2, eps);
}

fn main() {
    let eps: f32 = 0.00001;
    let sh3: i64[1] = [3];

    // ---- 1. y = x * x, loss = sum(y);  dy/dx = 2x ----------------------
    {
        let xv: f32[3] = [1.0, 2.0, 3.0];
        var x: u64 = mk(xv[..], sh3[..]);
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
        var xn: u64 = 0; var yn: u64 = 0; var ln: u64 = 0;
        assert(goose_grad::gg_leaf(g, x, 1, xn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mul(g, xn, xn, yn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sum(g, yn, ln) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);
        var r: f32[3] = [0.0, 0.0, 0.0];
        assert(get_grad(g, xn, r[..]) == goose_grad::SUCCESS);
        print("x*x      -> [", r[0], " ", r[1], " ", r[2], "]  expect [2 4 6]");
        assert(expect3(r[..], 2.0, 4.0, 6.0, eps));
        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
    }

    // ---- 2. y = mean(x * x);  dy/dx = 2x/3 ------------------------------
    {
        let xv: f32[3] = [1.0, 2.0, 3.0];
        var x: u64 = mk(xv[..], sh3[..]);
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
        var xn: u64 = 0; var sq: u64 = 0; var ln: u64 = 0;
        assert(goose_grad::gg_leaf(g, x, 1, xn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mul(g, xn, xn, sq) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mean(g, sq, ln) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);
        var r: f32[3] = [0.0, 0.0, 0.0];
        assert(get_grad(g, xn, r[..]) == goose_grad::SUCCESS);
        print("mean(x*x)-> [", r[0], " ", r[1], " ", r[2], "]  expect [0.667 1.333 2]");
        assert(expect3(r[..], 2.0 / 3.0, 4.0 / 3.0, 2.0, eps));
        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
    }

    // ---- 3. addition and subtraction gradients -------------------------
    {
        let av: f32[3] = [1.0, 2.0, 3.0];
        let bv: f32[3] = [10.0, 20.0, 30.0];
        var a: u64 = mk(av[..], sh3[..]);
        var b: u64 = mk(bv[..], sh3[..]);
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
        var an: u64 = 0; var bn: u64 = 0; var cn: u64 = 0; var ln: u64 = 0;
        assert(goose_grad::gg_leaf(g, a, 1, an) == goose_grad::SUCCESS);
        assert(goose_grad::gg_leaf(g, b, 1, bn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_add(g, an, bn, cn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sum(g, cn, ln) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);
        var ra: f32[3] = [0.0, 0.0, 0.0];
        var rb: f32[3] = [0.0, 0.0, 0.0];
        assert(get_grad(g, an, ra[..]) == goose_grad::SUCCESS);
        assert(get_grad(g, bn, rb[..]) == goose_grad::SUCCESS);
        print("a+b      -> da [", ra[0], " ", ra[1], " ", ra[2], "] db [", rb[0], " ", rb[1], " ", rb[2], "]");
        assert(expect3(ra[..], 1.0, 1.0, 1.0, eps));
        assert(expect3(rb[..], 1.0, 1.0, 1.0, eps));
        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);

        var g2: u64 = 0;
        assert(goose_grad::gg_graph_create(g2) == goose_grad::SUCCESS);
        var an2: u64 = 0; var bn2: u64 = 0; var cn2: u64 = 0; var ln2: u64 = 0;
        assert(goose_grad::gg_leaf(g2, a, 1, an2) == goose_grad::SUCCESS);
        assert(goose_grad::gg_leaf(g2, b, 0, bn2) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sub(g2, an2, bn2, cn2) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sum(g2, cn2, ln2) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g2, ln2) == goose_grad::SUCCESS);
        var ra2: f32[3] = [0.0, 0.0, 0.0];
        assert(get_grad(g2, an2, ra2[..]) == goose_grad::SUCCESS);
        print("a-b      -> da [", ra2[0], " ", ra2[1], " ", ra2[2], "]  expect [1 1 1]");
        assert(expect3(ra2[..], 1.0, 1.0, 1.0, eps));

        // A constant operand must never receive a gradient.
        var bgrad: u64 = 7;
        assert(goose_grad::gg_node_grad(g2, bn2, bgrad) == goose_grad::SUCCESS);
        print("constant operand grad handle: ", bgrad);
        assert(bgrad == 0);

        assert(goose_grad::gg_graph_destroy(g2) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(a) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(b) == goose_tensor::SUCCESS);
    }

    // ---- 4. matmul: C = A @ B, loss = sum(C) ---------------------------
    // dC = [[1,1],[1,1]]
    // dA = dC @ B^T = [[11,15],[11,15]]
    // dB = A^T @ dC = [[4,4],[6,6]]
    {
        let av: f32[4] = [1.0, 2.0, 3.0, 4.0];
        let bv: f32[4] = [5.0, 6.0, 7.0, 8.0];
        let sh2: i64[2] = [2, 2];
        var a: u64 = mk(av[..], sh2[..]);
        var b: u64 = mk(bv[..], sh2[..]);
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
        var an: u64 = 0; var bn: u64 = 0; var cn: u64 = 0; var ln: u64 = 0;
        assert(goose_grad::gg_leaf(g, a, 1, an) == goose_grad::SUCCESS);
        assert(goose_grad::gg_leaf(g, b, 1, bn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_matmul(g, an, bn, cn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sum(g, cn, ln) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);
        var da: f32[4] = [0.0, 0.0, 0.0, 0.0];
        var db: f32[4] = [0.0, 0.0, 0.0, 0.0];
        assert(get_grad(g, an, da[..]) == goose_grad::SUCCESS);
        assert(get_grad(g, bn, db[..]) == goose_grad::SUCCESS);
        print("matmul   -> dA [", da[0], " ", da[1], " / ", da[2], " ", da[3], "]");
        print("            dB [", db[0], " ", db[1], " / ", db[2], " ", db[3], "]");
        assert(close(da[0], 11.0, eps) && close(da[1], 15.0, eps));
        assert(close(da[2], 11.0, eps) && close(da[3], 15.0, eps));
        assert(close(db[0], 4.0, eps) && close(db[1], 4.0, eps));
        assert(close(db[2], 6.0, eps) && close(db[3], 6.0, eps));
        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(a) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(b) == goose_tensor::SUCCESS);
    }

    // ---- 5. x used by two different downstream ops ----------------------
    // y = x + x*x, loss = sum(y);  dy/dx = 1 + 2x = [3, 5, 7]
    {
        let xv: f32[3] = [1.0, 2.0, 3.0];
        var x: u64 = mk(xv[..], sh3[..]);
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
        var xn: u64 = 0; var sq: u64 = 0; var add: u64 = 0; var ln: u64 = 0;
        assert(goose_grad::gg_leaf(g, x, 1, xn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mul(g, xn, xn, sq) == goose_grad::SUCCESS);
        assert(goose_grad::gg_add(g, xn, sq, add) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sum(g, add, ln) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);
        var r: f32[3] = [0.0, 0.0, 0.0];
        assert(get_grad(g, xn, r[..]) == goose_grad::SUCCESS);
        print("x + x*x  -> [", r[0], " ", r[1], " ", r[2], "]  expect [3 5 7]");
        assert(expect3(r[..], 3.0, 5.0, 7.0, eps));
        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
    }

    // ---- 6. x*x*x:  d/dx = 3x^2 = [3, 12, 27] --------------------------
    {
        let xv: f32[3] = [1.0, 2.0, 3.0];
        var x: u64 = mk(xv[..], sh3[..]);
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
        var xn: u64 = 0; var sq: u64 = 0; var cu: u64 = 0; var ln: u64 = 0;
        assert(goose_grad::gg_leaf(g, x, 1, xn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mul(g, xn, xn, sq) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mul(g, sq, xn, cu) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sum(g, cu, ln) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);
        var r: f32[3] = [0.0, 0.0, 0.0];
        assert(get_grad(g, xn, r[..]) == goose_grad::SUCCESS);
        print("x*x*x    -> [", r[0], " ", r[1], " ", r[2], "]  expect [3 12 27]");
        assert(expect3(r[..], 3.0, 12.0, 27.0, eps));
        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
    }

    // ---- 7. transpose: B = A^T, C = B*B, loss = sum(C); dA = 2A --------
    // A = [[1,2,3],[4,5,6]]  ->  dA = [[2,4,6],[8,10,12]]
    {
        let av: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let sh23: i64[2] = [2, 3];
        var a: u64 = mk(av[..], sh23[..]);
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
        var an: u64 = 0; var tn: u64 = 0; var sq: u64 = 0; var ln: u64 = 0;
        assert(goose_grad::gg_leaf(g, a, 1, an) == goose_grad::SUCCESS);
        assert(goose_grad::gg_transpose(g, an, tn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mul(g, tn, tn, sq) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sum(g, sq, ln) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);
        var da: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert(get_grad(g, an, da[..]) == goose_grad::SUCCESS);
        print("transpose-> [", da[0], " ", da[1], " ", da[2], " / ", da[3], " ", da[4], " ", da[5], "]");
        assert(close(da[0], 2.0, eps) && close(da[1], 4.0, eps) && close(da[2], 6.0, eps));
        assert(close(da[3], 8.0, eps) && close(da[4], 10.0, eps) && close(da[5], 12.0, eps));
        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(a) == goose_tensor::SUCCESS);
    }

    // ---- 8. scalar multiply: y = 3x, loss = sum(y); dy/dx = 3 ----------
    {
        let xv: f32[3] = [1.0, 2.0, 3.0];
        var x: u64 = mk(xv[..], sh3[..]);
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
        var xn: u64 = 0; var yn: u64 = 0; var ln: u64 = 0;
        assert(goose_grad::gg_leaf(g, x, 1, xn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mul_scalar(g, xn, 3.0, yn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sum(g, yn, ln) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);
        var r: f32[3] = [0.0, 0.0, 0.0];
        assert(get_grad(g, xn, r[..]) == goose_grad::SUCCESS);
        print("3x       -> [", r[0], " ", r[1], " ", r[2], "]  expect [3 3 3]");
        assert(expect3(r[..], 3.0, 3.0, 3.0, eps));
        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
    }

    var lt: u64 = 1;
    var lb: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    print("live tensors=", lt, " bytes=", lb);
    assert(lt == 0 && lb == 0);

    print("GRAD OPS TEST PASSED");
}
