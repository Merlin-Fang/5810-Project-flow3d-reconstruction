"""Independent numerical references for the fresh16K pipeline's primitives."""
import unittest
import numpy as np
import jax
import jax.numpy as jnp
from flax import nnx
from experiments.cis5180_16k.chamfer import chamfer,safe_norm
from experiments.cis5180_16k.geometry import fps,neighbors,interpolate
from experiments.cis5180_16k.models import kl_diagonal,PCNEncoder
from experiments.cis5180_16k.rfnet import MaskedGroupNorm,adaptive_children,grouped_features,FeaturePropagation


def reference(a,b,kind):
    d=np.sqrt(np.square(a[:,:,None]-b[:,None]).sum(-1))
    if kind=='l2':d=d*d
    return .5*(d.min(-1).mean()+d.min(-2).mean())


class Correctness(unittest.TestCase):
    def test_exact_loss_gradient_and_finite_difference(self):
        rng=np.random.default_rng(518016)
        a=rng.normal(size=(2,7,3)).astype('f');b=rng.normal(size=(2,11,3)).astype('f')
        for kind in ['l1','l2']:
            f=lambda x:chamfer(x,jnp.asarray(b),kind,3,4)
            actual,grad=jax.value_and_grad(f)(jnp.asarray(a))
            self.assertAlmostEqual(float(actual),reference(a,b,kind),places=6)
            def dense(x):
                d=jnp.square(x[:,:,None]-jnp.asarray(b)[:,None]).sum(-1)
                if kind=='l1':d=jnp.sqrt(d)
                return .5*(d.min(-1).mean()+d.min(-2).mean())
            np.testing.assert_allclose(grad,jax.grad(dense)(jnp.asarray(a)),atol=2e-6,rtol=2e-5)
            for idx in [(0,1,0),(1,3,2),(0,5,1)]:
                ap=a.astype(float);am=a.astype(float);ap[idx]+=.0001;am[idx]-=.0001
                finite=(reference(ap,b,kind)-reference(am,b,kind))/.0002
                self.assertAlmostEqual(float(grad[idx]),finite,places=4)

    def test_directional_normalization_and_zero_subgradient(self):
        a=jnp.array([[[0.,0,0],[2.,0,0]]]);b=jnp.array([[[1.,0,0],[3.,0,0],[8.,0,0]]])
        for kind in ['l1','l2']:self.assertAlmostEqual(float(chamfer(a,b,kind,1,2)),reference(np.asarray(a),np.asarray(b),kind),places=6)
        g=jax.grad(lambda x:chamfer(x,a,'l1',1,2))(a)
        np.testing.assert_array_equal(g,np.zeros_like(a))
        np.testing.assert_array_equal(jax.grad(lambda x:safe_norm(x).sum())(jnp.zeros((2,3))),np.zeros((2,3)))

    def test_kl_analytic(self):
        zero=jnp.zeros((3,4));np.testing.assert_array_equal(kl_diagonal(zero,zero,zero,zero),np.zeros((3,4)))
        np.testing.assert_allclose(kl_diagonal(zero+1,zero+jnp.log(2.),zero,zero),.5*(2-np.log(2)),rtol=1e-6)

    def test_ragged_fps_against_numpy(self):
        a=np.random.default_rng(13).normal(size=(2,11,3)).astype('f');mask=np.arange(11)[None]<np.array([5,11])[:,None]
        ix,valid=fps(jnp.asarray(a),jnp.asarray(mask),8)
        for row in range(2):
            distance=np.full(11,np.inf);current=0;expected=[]
            for _ in range(8):
                expected.append(current);distance=np.minimum(distance,np.square(a[row]-a[row,current]).sum(-1));current=int(np.where(mask[row],distance,-np.inf).argmax())
            np.testing.assert_array_equal(ix[row],expected)
        np.testing.assert_array_equal(valid,np.arange(8)[None]<np.array([5,11])[:,None])

    def test_neighbors_and_interpolation_against_numpy(self):
        rng=np.random.default_rng(14);q=rng.normal(size=(2,5,3)).astype('f');r=rng.normal(size=(2,8,3)).astype('f');features=rng.normal(size=(2,8,4)).astype('f')
        mask=np.ones((2,8),bool);mask[0,6:]=False
        ix,valid,d2=neighbors(jnp.asarray(q),jnp.asarray(r),jnp.asarray(mask),3,radius=2.)
        d=np.square(q[:,:,None]-r[:,None]).sum(-1);d=np.where(mask[:,None],d,np.inf);order=np.argsort(d,axis=-1,kind='stable')[...,:3]
        np.testing.assert_array_equal(ix,order);dist=np.take_along_axis(d,order,-1);np.testing.assert_array_equal(valid,dist<=4.)
        weights=1/np.maximum(np.sqrt(dist),1e-8);weights/=weights.sum(-1,keepdims=True)
        expected=np.array([(features[i][order[i]]*weights[i,...,None]).sum(1) for i in range(2)])
        actual=interpolate(jnp.asarray(q),jnp.asarray(r),jnp.asarray(features),jnp.asarray(mask),jnp.ones((2,5),bool),3)
        np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=2e-6)

    def test_group_norm_against_masked_numpy(self):
        x=np.random.default_rng(15).normal(size=(2,4,3,8)).astype('f');mask=np.ones((2,4,3),bool);mask[0,2:]=False
        model=MaskedGroupNorm(8,nnx.Rngs(0),groups=2);h=x.reshape(2,4,3,2,4);w=mask[...,None,None]
        denom=w.sum((1,2,4),keepdims=True)*4;mean=(h*w).sum((1,2,4),keepdims=True)/denom
        variance=(np.square(h-mean)*w).sum((1,2,4),keepdims=True)/denom
        expected=((h-mean)/np.sqrt(variance+1e-5)).reshape(x.shape)*mask[...,None]
        np.testing.assert_allclose(model(jnp.asarray(x),jnp.asarray(mask)),expected,atol=2e-6)

    def test_adaptive_upsample_formula_and_count(self):
        rng=np.random.default_rng(16);p=rng.normal(size=(2,2048,3)).astype('f');d=rng.normal(size=(2,2048,27)).astype('f')
        center,fine=adaptive_children(jnp.asarray(p),jnp.asarray(d))
        expected=p+.001*d[...,:3]
        np.testing.assert_allclose(center,expected,atol=3e-7)
        np.testing.assert_allclose(fine,(expected[:,:,None]+.001/np.sqrt(8)*d[...,3:].reshape(2,2048,8,3)).reshape(2,16384,3),atol=5e-7)

    def test_pcn_masked_padding_and_seed_replay(self):
        x=jax.random.normal(jax.random.PRNGKey(1),(2,7,3));mask=jnp.ones((2,7),bool)
        encoder=PCNEncoder(nnx.Rngs(0));duplicate=PCNEncoder(nnx.Rngs(0))
        a=encoder(x,mask);np.testing.assert_array_equal(a,duplicate(x,mask))
        np.testing.assert_allclose(a,encoder(jnp.pad(x,((0,0),(0,4),(0,0)),constant_values=10000.),jnp.pad(mask,((0,0),(0,4)))),atol=1e-6,rtol=2e-5)

    def test_pdr_eleven_channel_grouping_against_numpy(self):
        rng=np.random.default_rng(17);q=rng.normal(size=(2,3,3)).astype('f');r=rng.normal(size=(2,5,3)).astype('f');h=rng.normal(size=(2,5,7)).astype('f')
        ix=np.broadcast_to(np.array([0,2,4]),(2,3,3));valid=np.ones(ix.shape,bool);valid[0,0,2]=False
        xyz=np.array([r[i][ix[i]] for i in range(2)]);features=np.array([h[i][ix[i]] for i in range(2)]);centers=np.broadcast_to(q[:,:,None],xyz.shape)
        d2=np.square(xyz-centers).sum(-1,keepdims=True);reciprocal=np.where(valid[...,None],1/(d2+1e-8),0.);weights=reciprocal/reciprocal.sum(2,keepdims=True)
        expected=np.concatenate((features,d2,weights,xyz,xyz-centers,centers),-1)
        actual=grouped_features(jnp.asarray(q),jnp.asarray(r),jnp.asarray(h),jnp.asarray(ix),jnp.asarray(valid),11)
        np.testing.assert_allclose(actual,expected,atol=1e-6,rtol=2e-6)

    def test_adaptive_propagation_has_parameter_and_geometry_gradients(self):
        rng=np.random.default_rng(18);hi=jnp.array(rng.normal(size=(2,5,3)),dtype='f');lo=hi[:,:3];skip=jnp.array(rng.normal(size=(2,5,8)),dtype='f');low=skip[:,:3]
        hm=jnp.ones((2,5),bool);lm=jnp.ones((2,3),bool);module=FeaturePropagation(8,8,8,nnx.Rngs(0))
        value,grad=nnx.value_and_grad(lambda m:jnp.square(m(hi,lo,hm,lm,skip,low)).mean())(module)
        self.assertTrue(np.isfinite(float(value)))
        self.assertTrue(all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(grad)))
        self.assertGreater(sum(float(jnp.square(x).sum()) for x in jax.tree.leaves(grad['adaptive'])),0.)
        shifted=hi.at[0,0,1].add(.02)
        self.assertGreater(float(jnp.abs(module(hi,lo,hm,lm,skip,low)-module(shifted,lo,hm,lm,skip,low)).max()),1e-7)


if __name__=='__main__':unittest.main()
