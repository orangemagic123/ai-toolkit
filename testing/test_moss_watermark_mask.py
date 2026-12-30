"""CPU integration tests for MOSS watermark masks with the real dataset and loss."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from torchvision import transforms

from toolkit.config_modules import DatasetConfig, TrainConfig
from toolkit.data_loader import AiToolkitDataset, dto_collation
from toolkit.data_transfer_object.data_loader import FileItemDTO
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer


class WatermarkMaskTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / 'sample.png'
        Image.new('RGB', (200, 100), 'white').save(self.image)
        self.sd = SimpleNamespace(
            get_bucket_divisibility=lambda: 16, get_latent_space_version=lambda: 'test',
            get_text_embedding_space_version=lambda: 'test', vae=None, unet=None,
            model_config=SimpleNamespace(), load_rgba=False, use_raw_control_images=False,
            encode_control_in_text_embeddings=False, te_padding_side='right', adapter=None,
            is_flow_matching=False, prediction_type='epsilon', scale_loss=lambda loss: loss,
            device='cpu', device_torch='cpu', torch_dtype=torch.float32,
            set_device_state_preset=lambda preset: None, restore_device_state=lambda: None,
            encode_images=lambda images: torch.nn.functional.avg_pool2d(images, 8),
        )

    def item(self, *boxes, **options):
        value = {
            'caption': dict.fromkeys(('short', 'medium', 'long'), 'A test image.'),
            'watermark': [{'box_2d': box, 'label': 'Signature'} for box in boxes],
        }
        self.image.with_suffix('.json').write_text(json.dumps(value), encoding='utf-8')
        config = DatasetConfig(folder_path=str(self.root), caption_format='moss_json',
                               mask_watermarks=True, resolution=64, **options)
        item = FileItemDTO(path=str(self.image), dataset_config=config)
        item.load_caption()
        return item

    def test_yx_boxes_flip_before_crop_and_ignore_outside_boxes(self):
        item = self.item([100, 600, 300, 850], [300, 0, 500, 50], [110, 610, 120, 620])
        item.crop_x, item.crop_width = 50, 100
        expected = torch.zeros(10, 10, dtype=torch.uint8)
        expected[1:3, 7:10] = 1
        self.assertTrue(torch.equal(item.watermark_mask(10, 10), expected))
        item.flip_x = item.flip_y = True
        self.assertTrue(torch.equal(item.watermark_mask(10, 10), expected.flip((0, 1))))

    def test_mixed_batch_loss_and_legacy_double_rows(self):
        marked = self.item([431, 710, 489, 767], [1, 1, 2, 2], mask_min_value=0.1, invert_mask=True)
        unmarked = self.item()
        for item in (marked, unmarked):
            item.load_and_process_image(transforms.ToTensor())
        self.assertTrue(torch.equal(marked.tensor, unmarked.tensor))
        self.assertEqual(marked.caption, unmarked.caption)
        batch = dto_collation([unmarked, marked])
        self.assertIsNone(batch.mask_tensor)  # also used for inpainting
        pred = torch.ones(2, 4, 10, 20, requires_grad=True)
        zero = torch.zeros_like(pred)
        self.assertIsNone(dto_collation([unmarked]).get_watermark_loss_mask(zero[:1]))
        mask = batch.get_watermark_loss_mask(zero)
        expected = torch.zeros(2, 1, 10, 20, dtype=torch.bool)
        expected[1, 0, 4, 14:16] = True
        expected[1, 0, 0, 0] = True
        self.assertTrue(torch.equal(mask == 0, expected))
        self.assertTrue(torch.all(mask[0] == 1))
        doubled = batch.get_watermark_loss_mask(zero.repeat(2, 1, 1, 1))
        self.assertTrue(torch.equal(doubled, mask.repeat(2, 1, 1, 1)))
        trainer = SimpleNamespace(sd=self.sd, train_config=TrainConfig(dtype='float32'),
                                  device_torch='cpu', dfe=None, adapter=None)
        loss = SDTrainer.calculate_loss(trainer, pred, zero, zero, torch.zeros(2), batch, mask_multiplier=mask)
        loss.backward()
        self.assertTrue(torch.equal(pred.grad == 0, expected.expand_as(pred)))
        self.assertAlmostEqual(loss.item(), 1.0, places=5)

    def test_center_crop_and_spatial_augmentation(self):
        item = self.item([200, 250, 400, 350], buckets=False, replay_transforms=False,
                         augmentations=[{'method': 'HorizontalFlip', 'params': {'p': 1.0}}])
        item.load_and_process_image(transforms.ToTensor())
        result = item.watermark_mask(8, 8)
        expected = torch.zeros(8, 8)
        expected[1:4, 6:8] = 1
        self.assertTrue(torch.equal(result, expected))
        item.load_and_process_image(transforms.ToTensor())
        self.assertTrue(torch.equal(item.watermark_mask(8, 8), expected))

    def test_mask_combines_with_focus(self):
        folder = self.root / 'masks'
        folder.mkdir()
        focus = Image.new('L', (200, 100), 255)
        focus.paste(0, (0, 0, 100, 100))
        focus.save(folder / self.image.name)
        item = self.item([1, 501, 2, 502], mask_path=str(folder))
        item.load_and_process_image(transforms.ToTensor())
        batch = dto_collation([item])
        batch.latents = torch.zeros(1, 4, 8, 16)
        focus_mask = torch.nn.functional.interpolate(batch.mask_tensor, (8, 16))
        mask = focus_mask * batch.get_watermark_loss_mask(batch.latents)
        self.assertTrue(torch.all(mask[:, :, :, :8] == 0))
        self.assertEqual(mask[0, 0, 0, 8], 0)
        self.assertGreater(mask[0, 0, 0, 9], 0)

    @unittest.skipUnless(find_spec('pkg_resources'), 'pytorch-wavelets 1.3 requires pkg_resources')
    def test_wavelet_excludes_overlapping_haar_patch(self):
        item = self.item([1, 501, 2, 502])
        item.load_and_process_image(transforms.ToTensor())
        batch = dto_collation([item])
        batch.latents = torch.zeros(1, 4, 8, 16)
        mask = batch.get_watermark_loss_mask(batch.latents)
        trainer = SimpleNamespace(sd=self.sd, train_config=TrainConfig(dtype='float32', loss_type='wavelet'),
                                  device_torch='cpu', dfe=None, adapter=None)
        pred = torch.ones_like(batch.latents, requires_grad=True)
        loss = SDTrainer.calculate_loss(trainer, pred, batch.latents, batch.latents,
                                        torch.zeros(1), batch, mask_multiplier=mask)
        loss.backward()
        self.assertTrue(torch.all(pred.grad[:, :, :2, 8:10] == 0))
        self.assertTrue(torch.all(pred.grad[:, :, 2:, 8:] != 0))

    def test_fully_masked_crop_is_finite(self):
        item = self.item([0, 0, 1000, 1000])
        item.load_and_process_image(transforms.ToTensor())
        mask = dto_collation([item]).get_watermark_loss_mask(torch.empty(1, 4, 8, 16))
        self.assertTrue(torch.all(mask == 0))

    def test_random_crop_survives_disk_cache_and_memory_reload(self):
        item = self.item([0, 500, 400, 600], buckets=False, random_crop=True,
                         cache_latents_to_disk=True, cache_latents_num_workers=1)
        config = item.dataset_config
        with patch.object(transforms.RandomCrop, 'get_params', return_value=(8, 100, 64, 64)):
            first = AiToolkitDataset(config, sd=self.sd)._get_single_item(0)
        expected = torch.zeros(8, 8, dtype=torch.uint8)
        expected[:4, :3] = 1
        self.assertTrue(torch.equal(first.watermark_mask(8, 8), expected))
        self.sd.encode_images = lambda _: self.fail('expected a cache hit')
        for in_memory in (False, True):
            config.cache_latents = in_memory
            cached = AiToolkitDataset(config, sd=self.sd)._get_single_item(0)
            self.assertIsNone(cached.tensor)
            self.assertTrue(torch.equal(cached.watermark_mask(8, 8), expected))


if __name__ == '__main__':
    unittest.main()
