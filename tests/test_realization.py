"""FlowRealization contract: the only way a flow is applied.

Run from the repository root:

    python -m unittest tests.test_realization
"""

import unittest

import torch

from src.resnet_lddmm.resnet_flow.conditioning.film import ConcatConditioning
from src.resnet_lddmm.resnet_flow.fields.time_varying import TimeVaryingField
from src.resnet_lddmm.resnet_flow.flow import Flow
from src.resnet_lddmm.resnet_flow.integrators import Euler, Identity
from src.resnet_lddmm.resnet_flow.realization import FlowRealization


def _flow(n_z=None, num_steps=3):
    conditioning = None if n_z is None else ConcatConditioning(n_z=n_z)
    field = TimeVaryingField(num_blocks=num_steps, width=16, conditioning=conditioning)
    # Zero-initialised output layers make the flow the identity; perturb them so
    # the tests exercise a real deformation.
    torch.manual_seed(0)
    for block in field.blocks:
        torch.nn.init.normal_(block.proj.weight, std=0.1)
    return Flow(field, num_steps=num_steps)


class DirectCallsAreRejected(unittest.TestCase):

    def test_calling_the_flow_raises(self):
        flow = _flow()
        with self.assertRaisesRegex(TypeError, "realize"):
            flow(torch.rand(1, 5, 3))
        with self.assertRaisesRegex(TypeError, "realize"):
            flow.inverse(torch.rand(1, 5, 3))

    def test_frozen_flow_raises_too(self):
        frozen = Flow(_flow().field, integrator=Identity(), num_steps=3)
        with self.assertRaisesRegex(TypeError, "realize"):
            frozen(torch.rand(1, 5, 3))


class Broadcasting(unittest.TestCase):

    def test_unconditioned_accepts_any_batch(self):
        phi = _flow().realize()
        self.assertIsNone(phi.batch)
        points = torch.rand(4, 7, 3)
        self.assertIs(phi.expand(points), points)

    def test_single_cloud_broadcasts_across_codes(self):
        phi = _flow(n_z=2).realize(torch.rand(3, 2))
        self.assertEqual(phi.batch, 3)
        self.assertEqual(phi.expand(torch.rand(1, 7, 3)).shape, (3, 7, 3))
        self.assertEqual(phi(torch.rand(1, 7, 3)).points.shape, (4, 3, 7, 3))

    def test_mismatched_batch_is_an_error(self):
        phi = _flow(n_z=2).realize(torch.rand(3, 2))
        with self.assertRaisesRegex(ValueError, "batch of 2"):
            phi(torch.rand(2, 7, 3))


class OneMapEverywhere(unittest.TestCase):

    def test_matches_the_integrator(self):
        flow = _flow(n_z=2)
        code = torch.rand(2, 2)
        points = torch.rand(2, 9, 3)
        phi = flow.realize(code)
        expected = Euler().forward(points, phi.dynamics)
        self.assertTrue(torch.equal(phi(points).points, expected.points))
        expected_inv = Euler().inverse(points, phi.dynamics)
        self.assertTrue(torch.equal(phi.inverse(points).points, expected_inv.points))

    def test_subset_of_points_follows_the_same_map(self):
        # Pointwise field: deforming a subset equals subsetting the deformation,
        # up to float round-off from BLAS kernels chosen by matrix size.
        phi = _flow().realize()
        points = torch.rand(1, 40, 3)
        idx = torch.tensor([0, 3, 17, 39])
        torch.testing.assert_close(phi(points[:, idx]).end, phi(points).end[:, idx],
                                   rtol=0, atol=1e-6)

    def test_inverse_approximately_undoes_forward(self):
        phi = _flow().realize()
        points = torch.rand(1, 20, 3)
        back = phi.inverse(phi(points).end).end
        self.assertLess((back - points).abs().max().item(), 1e-2)


class Detached(unittest.TestCase):

    def test_detached_cuts_the_code_but_not_the_flow(self):
        flow = _flow(n_z=2)
        code = torch.rand(1, 2, requires_grad=True)
        phi = flow.realize(code).detached()
        self.assertFalse(phi.code.requires_grad)
        phi(torch.rand(1, 6, 3)).end.sum().backward()
        self.assertIsNone(code.grad)
        self.assertIsNotNone(flow.field.blocks[0].proj.weight.grad)

    def test_detached_is_the_same_map(self):
        flow = _flow(n_z=2)
        code = torch.rand(1, 2, requires_grad=True)
        points = torch.rand(1, 6, 3)
        live, cut = flow.realize(code), flow.realize(code).detached()
        self.assertTrue(torch.equal(live(points).points, cut(points).points))


class IdentityRealization(unittest.TestCase):

    def test_identity_integrator_leaves_points_unchanged(self):
        flow = Flow(_flow().field, integrator=Identity(), num_steps=3)
        self.assertTrue(flow.frozen)
        phi = flow.realize()
        self.assertIsInstance(phi, FlowRealization)
        points = torch.rand(1, 8, 3)
        self.assertTrue(torch.equal(phi(points).end, points))
        self.assertTrue(torch.equal(phi.inverse(points).end, points))
        self.assertEqual(phi(points).kinetic_energy().item(), 0.0)

    def test_frozen_flow_keeps_the_state_dict_keys(self):
        # Freezing is a choice of integrator, so a pose-only checkpoint loads into a
        # live flow and back -- including the old IdentityFlowWrapper layout.
        live = _flow()
        frozen = Flow(_flow().field, integrator=Identity(), num_steps=3)
        self.assertEqual(set(frozen.state_dict()), set(live.state_dict()))
        legacy = {"wrapped_flow." + k: v for k, v in live.state_dict().items()}
        frozen.load_state_dict(legacy)
        for key, value in live.state_dict().items():
            self.assertTrue(torch.equal(frozen.state_dict()[key], value))


if __name__ == "__main__":
    unittest.main()
