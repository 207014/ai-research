//! Fused custom GPU kernels for the delta association law (burn-cubecl / cubecl 0.5).
//!
//! Goal: collapse the many tiny kernel launches of the delta chunk step into a
//! few large kernels. This module currently fuses `tri_inv` — the (I-A)^-1
//! computation that the reference implements with ~10 batched matmuls + adds
//! (repeated squaring). Here it is a single kernel: one cube per (batch,head,chunk)
//! tile computes the exact unit-lower-triangular inverse by forward substitution
//! in shared memory. The mathematical result is identical to (I-A)^-1; only the
//! floating-point accumulation order differs (verified against the burn reference).
//!
//! Backward is exact: T = (I-A)^-1 => dT = T dA T => grad_A = T^T grad_T T^T.
//! It is registered through burn-autodiff's official `Backward` extension pattern.

use burn_autodiff::checkpoint::base::Checkpointer;
use burn_autodiff::checkpoint::strategy::CheckpointStrategy;
use burn_autodiff::grads::Gradients;
use burn_autodiff::ops::{Backward, Ops, OpsKind};
use burn_autodiff::Autodiff;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::ops::numeric::empty_device;
use burn_cubecl::tensor::CubeTensor;
use burn_cubecl::{BoolElement, CubeBackend, CubeRuntime, FloatElement, IntElement};
use burn_tensor::backend::Backend;
use burn_tensor::ops::FloatTensor;
use cubecl::prelude::*;

/// Tensor-level wrapper: T = (I - A)^-1 via the fused kernel (with autodiff).
pub fn tri_inv<B: FusedOps>(a: burn_tensor::Tensor<B, 5>, c: usize) -> burn_tensor::Tensor<B, 5> {
    let prim = a.into_primitive().tensor();
    let out = B::fused_tri_inv(prim, c);
    burn_tensor::Tensor::from_primitive(burn_tensor::TensorPrimitive::Float(out))
}

/// One cube per (batch, head, chunk) tile. `a`/`out` are contiguous
/// [batch, head, n, c, c]. Computes T = (I - A)^-1 for strictly-lower-triangular
/// nilpotent A via forward substitution: T = I + A T, row by row.
#[cube(launch)]
fn tri_inv_kernel<F: Float>(a: &Tensor<F>, out: &mut Tensor<F>, #[comptime] c: u32) {
    let tile = CUBE_POS_X;
    let base = tile * c * c;
    let j = UNIT_POS_X;

    let mut st = SharedMemory::<F>::new(c * c);

    // T[i, j] = delta_ij + sum_{k=j}^{i-1} A[i, k] * T[k, j]
    let mut i = 0u32;
    while i < c {
        if j < c {
            let mut acc = F::new(0.0_f32);
            if i == j {
                acc = F::new(1.0_f32);
            }
            let mut k = j;
            while k < i {
                acc += a[base + i * c + k] * st[k * c + j];
                k += 1;
            }
            st[i * c + j] = acc;
        }
        sync_units();
        i += 1;
    }

    // Write the tile back to global memory (column j handled by unit j).
    let mut row = 0u32;
    while row < c {
        if j < c {
            out[base + row * c + j] = st[row * c + j];
        }
        row += 1;
    }
}

/// Launch the fused tri_inv kernel on a contiguous [.., c, c] tensor.
pub fn launch_tri_inv<R: CubeRuntime, F: FloatElement>(a: CubeTensor<R>, c: usize) -> CubeTensor<R> {
    let a = into_contiguous(a);
    let shape = a.shape.clone();
    let ndims = shape.num_dims();
    let num_tiles: usize = shape.dims[..ndims - 2].iter().product();
    let out = empty_device::<R, F>(a.client.clone(), a.device.clone(), shape);

    let cube_dim = CubeDim::new(c as u32, 1, 1);
    let cube_count = CubeCount::Static(num_tiles as u32, 1, 1);

    tri_inv_kernel::launch::<F, R>(
        &a.client,
        cube_count,
        cube_dim,
        a.as_tensor_arg::<F>(1),
        out.as_tensor_arg::<F>(1),
        c as u32,
    );

    out
}

/// Custom-op extension trait. Implemented for the raw cube backend (kernel
/// launch) and for `Autodiff<B>` (forward + registered exact backward).
pub trait FusedOps: Backend {
    /// T = (I - A)^-1 for a batched strictly-lower-triangular nilpotent A.
    fn fused_tri_inv(a: FloatTensor<Self>, c: usize) -> FloatTensor<Self>;
}

impl<R: CubeRuntime, F: FloatElement, I: IntElement, BT: BoolElement> FusedOps
    for CubeBackend<R, F, I, BT>
{
    fn fused_tri_inv(a: FloatTensor<Self>, c: usize) -> FloatTensor<Self> {
        launch_tri_inv::<R, F>(a, c)
    }
}

impl<B: FusedOps, C: CheckpointStrategy> FusedOps for Autodiff<B, C> {
    fn fused_tri_inv(a: FloatTensor<Self>, c: usize) -> FloatTensor<Self> {
        #[derive(Debug)]
        struct TriInvBackward;

        impl<B2: Backend> Backward<B2, 1> for TriInvBackward {
            // Saved output T (compute-bound: not recomputed).
            type State = FloatTensor<B2>;

            fn backward(
                self,
                ops: Ops<Self::State, 1>,
                grads: &mut Gradients,
                _checkpointer: &mut Checkpointer,
            ) {
                let t = ops.state;
                let grad_t = grads.consume::<B2>(&ops.node);
                // grad_A = T^T @ grad_T @ T^T
                let tt = B2::float_transpose(t.clone());
                let m = B2::float_matmul(tt.clone(), grad_t);
                let grad_a = B2::float_matmul(m, tt);
                if let Some(node) = ops.parents[0].as_ref() {
                    grads.register::<B2>(node.id, grad_a);
                }
            }
        }

        match TriInvBackward
            .prepare::<C>([a.node.clone()])
            .compute_bound()
            .stateful()
        {
            OpsKind::Tracked(prep) => {
                let t = B::fused_tri_inv(a.primitive.clone(), c);
                prep.finish(t.clone(), t)
            }
            OpsKind::UnTracked(prep) => prep.finish(B::fused_tri_inv(a.primitive, c)),
        }
    }
}