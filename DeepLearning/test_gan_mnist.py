"""CPU correctness checks; synthetic images avoid dataset downloads."""
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from Generative.GAN_MNIST import Discriminator, GAN, Generator, initialize_weights


def snapshot(module):
    return [parameter.detach().clone() for parameter in module.parameters()]


def changed(before, module):
    return any(not torch.equal(old, current.detach())
               for old, current in zip(before, module.parameters()))


class GANTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(42)
        self.temporary = tempfile.TemporaryDirectory(prefix="mnist-gan-test-")
        self.addCleanup(self.temporary.cleanup)
        images = torch.rand(9, 1, 28, 28) * 2 - 1
        self.loader = DataLoader(TensorDataset(images, torch.zeros(9, dtype=torch.long)), batch_size=4)
        self.gan = GAN(n_epochs=1, batch_size=4, z_dim=8, hidden_dim=8, device="cpu",
                       output_dir=self.temporary.name, loaders=(self.loader,) * 3)

    def test_shapes_range_and_singleton_batch_for_both_sizes(self):
        for size in (28, 32):
            for batch in (1, 3):
                with self.subTest(size=size, batch=batch):
                    generator = Generator(8, 8, 1, size)
                    discriminator = Discriminator(1, 8, 1, size)
                    fake = generator(torch.randn(batch, 8))
                    self.assertEqual(tuple(fake.shape), (batch, 1, size, size))
                    self.assertEqual(tuple(discriminator(fake).shape), (batch, 1))
                    self.assertLessEqual(fake.max().item(), 1)
                    self.assertGreaterEqual(fake.min().item(), -1)

    def test_discriminator_update_does_not_backpropagate_to_generator(self):
        images, _ = next(iter(self.loader))
        fake = self.gan.G(torch.randn(images.size(0), 8))
        before_g, before_d = snapshot(self.gan.G), snapshot(self.gan.D)
        loss = self.gan.update_discriminator(images, fake)
        self.assertTrue(math.isfinite(loss))
        self.assertTrue(changed(before_d, self.gan.D))
        self.assertFalse(changed(before_g, self.gan.G))
        self.assertTrue(all(parameter.grad is None for parameter in self.gan.G.parameters()))

    def test_generator_update_flows_through_frozen_discriminator(self):
        images, _ = next(iter(self.loader))
        fake = self.gan.G(torch.randn(images.size(0), 8))
        # Reusing G's graph must work across D's update without retain_graph=True.
        self.gan.update_discriminator(images, fake)
        before_g, before_d = snapshot(self.gan.G), snapshot(self.gan.D)
        loss = self.gan.update_generator(fake)
        self.assertTrue(math.isfinite(loss))
        self.assertTrue(changed(before_g, self.gan.G))
        self.assertFalse(changed(before_d, self.gan.D))
        self.assertTrue(all(parameter.grad is None for parameter in self.gan.D.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in self.gan.D.parameters()))

    def test_evaluation_preserves_modes_weights_and_batchnorm_buffers(self):
        self.gan.G.train()
        self.gan.D.eval()
        before_g = {name: value.clone() for name, value in self.gan.G.state_dict().items()}
        before_d = {name: value.clone() for name, value in self.gan.D.state_dict().items()}
        metrics = self.gan.evaluate()
        self.assertEqual(metrics["images"], 9)
        self.assertTrue(all(math.isfinite(value) for value in metrics.values()))
        self.assertTrue(self.gan.G.training)
        self.assertFalse(self.gan.D.training)
        for before, model in ((before_g, self.gan.G), (before_d, self.gan.D)):
            for name, value in model.state_dict().items():
                torch.testing.assert_close(before[name], value, rtol=0, atol=0)

    def test_full_epoch_singleton_last_batch_artifacts_and_reload(self):
        with contextlib.redirect_stdout(io.StringIO()):
            history = self.gan.train(max_batches=3, eval_batches=1)
        self.assertEqual(len(history["D_loss"]), 1)
        self.assertEqual(history["validation"][0]["images"], 4)
        root = Path(self.temporary.name)
        self.assertGreater((root / "epoch_001.png").stat().st_size, 0)
        self.assertEqual(json.loads((root / "history.json").read_text()), history)
        checkpoint = torch.load(root / "checkpoint.pt", weights_only=True, map_location="cpu")
        self.assertEqual(checkpoint["epoch"], 1)
        self.assertTrue(checkpoint["G_optimizer"]["state"])
        self.assertTrue(checkpoint["D_optimizer"]["state"])
        restored = Generator(8, 8, 1, 28)
        restored.load_state_dict(checkpoint["G"])
        restored.eval()
        self.gan.G.eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(checkpoint["sample_z"]), self.gan.G(self.gan.sample_z))

    def test_explicit_shape_errors(self):
        with self.assertRaisesRegex(ValueError, "latent vectors"):
            self.gan.G(torch.randn(2, 7))
        with self.assertRaisesRegex(ValueError, "Expected"):
            self.gan.D(torch.randn(2, 784))
        with self.assertRaises(ValueError):
            Generator(input_size=30)
        with self.assertRaises(ValueError):
            Discriminator(output_dim=10)

    def test_initialize_weights(self):
        convolution = torch.nn.Conv2d(1, 4, 3)
        convolution.apply(initialize_weights)
        self.assertTrue(torch.isfinite(convolution.weight).all())
        torch.testing.assert_close(convolution.bias, torch.zeros_like(convolution.bias))
        batchnorm = torch.nn.BatchNorm2d(4)
        batchnorm.apply(initialize_weights)
        torch.testing.assert_close(batchnorm.bias, torch.zeros_like(batchnorm.bias))


if __name__ == "__main__":
    unittest.main()
