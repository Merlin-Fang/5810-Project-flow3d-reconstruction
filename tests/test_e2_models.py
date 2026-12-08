"""E2 conditioning, local interactions and independent PRNG controls."""

import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
import unittest
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from configs.car_fm_e2_standard import get_config
from models.patch_anchor import Geometry,freeze_geometry
from models.patch_fm import PatchFM,sample,condition


def small_config(source='standard'):
    c=get_config();c.source_distribution=source
    c.embedding_dim=c.encoder.hidden_dim=c.decoder.hidden_dim=16
    c.encoder.num_layers=c.decoder.num_layers=1
    c.encoder.num_slices=c.patch.local_slices=4
    return c


class ModelTests(unittest.TestCase):
    def models(self):
        c=small_config();a=PatchFM(c,geometry=freeze_geometry(Geometry(c)))
        d=small_config('anchor');b=PatchFM(d,geometry=freeze_geometry(Geometry(d)))
        return c,a,b

    def test_geometry_count_freeze_and_ab_parameter_identity(self):
        c,a,b=self.models();obs=jnp.ones((2,5,3));mask=jnp.ones((2,5),bool)
        tokens,anchors,features=a.geometry(obs,mask)
        self.assertEqual(tokens.shape,(2,4,16));self.assertEqual(anchors.shape,(2,64,3));self.assertEqual(features.shape,(2,64,16))
        self.assertEqual(jax.tree.leaves(nnx.state(a.geometry,nnx.Param)),[])
        for x,y in zip(jax.tree.leaves(nnx.state(a.decoder)),jax.tree.leaves(nnx.state(b.decoder))):np.testing.assert_array_equal(x,y)
        for x,y in zip(a.geometry(obs,mask),b.geometry(obs,mask)):np.testing.assert_array_equal(x,y)
        for x,y in zip(condition(a,obs,mask),condition(b,obs,mask)):np.testing.assert_array_equal(x,y)

    def test_fm_supervises_patch_feature_projection_and_leaves_geometry_frozen(self):
        import optax
        _,model,_=self.models()
        rng=np.random.default_rng(19)
        obs=jnp.asarray(rng.normal(size=(2,5,3)),dtype=jnp.float32)
        targets=jnp.asarray(rng.normal(size=(2,2,16,3)),dtype=jnp.float32)
        queries=jnp.array([[1,3],[2,4]])
        mask=jnp.ones((2,5),bool)
        geometry=[np.asarray(v).copy() for v in jax.tree.leaves(nnx.state(model.geometry))]
        before=[np.asarray(v).copy() for v in jax.tree.leaves(nnx.state(model.decoder.patch_features))]
        @nnx.jit
        def update(m,opt):
            loss,grad=nnx.value_and_grad(lambda net:net(obs,targets,context_mask=mask,patch_queries=queries))(m)
            feature_norm=optax.tree.norm(grad['decoder']['patch_features'])
            opt.update(m,grad)
            return loss,feature_norm
        optimizer=nnx.Optimizer(model,optax.adam(1e-3),wrt=nnx.Param)
        loss,norm=update(model,optimizer)
        self.assertTrue(np.isfinite(loss));self.assertGreater(float(norm),1e-7)
        after=jax.tree.leaves(nnx.state(model.decoder.patch_features))
        self.assertGreater(sum(float(np.sum((a-np.asarray(b))**2)) for a,b in zip(before,after)),0)
        for a,b in zip(geometry,jax.tree.leaves(nnx.state(model.geometry))):np.testing.assert_array_equal(a,b)

    def test_common_gaussian_patch_times_interpolation_and_source_transform(self):
        c,a,b=self.models()
        target=jnp.asarray(np.random.default_rng(7).normal(size=(3,8,256,3)),dtype=jnp.float32)
        anchors=jnp.asarray(np.random.default_rng(3).normal(size=(3,8,3)),dtype=jnp.float32)
        ea,ta,xa,va,sa=a.training_path(target,anchors)
        eb,tb,xb,vb,sb=b.training_path(target,anchors)
        np.testing.assert_array_equal(ea,eb);np.testing.assert_array_equal(ta,tb)
        np.testing.assert_array_equal(sa,ea)
        np.testing.assert_allclose(sb,anchors[:,:,None]+c.source_sigma*ea,atol=1e-7)
        np.testing.assert_array_equal(ta,jnp.broadcast_to(ta[:,:,:1],ta.shape))
        self.assertGreater(float(ta[:,:,0].std()),.05)
        self.assertLess(abs(float(ea.mean())),.03);self.assertLess(abs(float(ea.std())-1),.03)
        np.testing.assert_allclose(xa,(1-ta[...,None])*sa+ta[...,None]*target)
        np.testing.assert_allclose(va,target-sa);np.testing.assert_allclose(vb,target-sb)

    def test_patch_locality_equivariance_and_query_feature_conditioning(self):
        _,model,_=self.models();rng=np.random.default_rng(11)
        x=jnp.asarray(rng.normal(size=(4,16,3)),dtype=jnp.float32)
        t=jnp.full((4,16),.5);tokens=jnp.asarray(rng.normal(size=(4,4,16)),dtype=jnp.float32)
        anchors=jnp.asarray(rng.normal(size=(4,3)),dtype=jnp.float32)
        features=jnp.asarray(rng.normal(size=(4,16)),dtype=jnp.float32)
        output=model.decoder(x,t,tokens,anchors,features)
        order=rng.permutation(16)
        np.testing.assert_allclose(model.decoder(x[:,order],t[:,order],tokens,anchors,features),output[:,order],atol=3e-6)
        changed=x.at[1:].add(3.)
        np.testing.assert_array_equal(model.decoder(changed,t,tokens,anchors,features)[0],output[0])
        np.testing.assert_allclose(model.decoder(x[:1],t[:1],tokens[:1],anchors[:1],features[:1]),output[:1],atol=3e-6)
        changed=x.at[:,1:].add(jnp.array([1.,-.3,.6]))
        self.assertGreater(float(jnp.linalg.norm(model.decoder(changed,t,tokens,anchors,features)[:,0]-output[:,0])),1e-5)
        self.assertGreater(float(jnp.linalg.norm(model.decoder(x,t,tokens,anchors,features+1)-output)),1e-5)

    def test_no_gt_full_assembly_from_conditioning_only(self):
        c,model,_=self.models()
        tokens,anchors,features=condition(model,jnp.zeros((1,4,3)),jnp.ones((1,4),bool))
        prediction=sample(model,(tokens[0],anchors[0],features[0]),jax.random.key(9),steps=2)
        self.assertEqual(prediction.shape,(16384,3));self.assertTrue(np.isfinite(prediction).all())


if __name__=='__main__':unittest.main()
