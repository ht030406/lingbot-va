import unittest

import torch

from wan_va.modules.model import NPUAttnFunc


class TrainingAttentionMaskTest(unittest.TestCase):
    def test_npu_mask_matches_block_causal_policy(self):
        latent_shape = (2, 48, 4, 4, 4)
        action_shape = (2, 30, 4, 2, 1)
        patch_size = (1, 2, 2)
        chunk_size = 2
        window_size = 4
        padded_length = 16

        NPUAttnFunc.init_mask(
            latent_shape,
            action_shape,
            padded_length,
            chunk_size,
            window_size,
            patch_size,
            device=torch.device("cpu"),
        )

        batch_size, _, latent_frames, latent_height, latent_width = latent_shape
        _, _, action_frames, action_height, action_width = action_shape
        latent_seq = (
            torch.arange(batch_size)[:, None, None, None]
            .expand(
                -1,
                latent_frames,
                latent_height // patch_size[1],
                latent_width // patch_size[2],
            )
            .flatten()
        )
        action_seq = (
            torch.arange(batch_size)[:, None, None, None]
            .expand(-1, action_frames, action_height, action_width)
            .flatten()
        )
        seq = torch.cat([latent_seq] * 2 + [action_seq] * 2)

        latent_frame = (
            torch.arange(latent_frames)[None, :, None, None]
            .expand(
                batch_size,
                -1,
                latent_height // patch_size[1],
                latent_width // patch_size[2],
            )
            .flatten()
        )
        action_frame = (
            torch.arange(action_frames)[None, :, None, None]
            .expand(batch_size, -1, action_height, action_width)
            .flatten()
        )
        frame = torch.cat(
            [latent_frame // chunk_size * 2] * 2
            + [action_frame // chunk_size * 2 + 1] * 2
        )
        noise = torch.cat(
            [
                torch.zeros_like(latent_frame),
                torch.ones_like(latent_frame),
                torch.zeros_like(action_frame),
                torch.ones_like(action_frame),
            ]
        )

        q_frame, kv_frame = frame[:, None], frame[None, :]
        q_noise, kv_noise = noise[:, None], noise[None, :]
        expected = (
            ((q_noise == 1) & (kv_noise == 1) & (kv_frame <= q_frame))
            | ((q_noise == 0) & (kv_noise == 1) & (kv_frame < q_frame))
            | ((q_noise == 0) & (kv_noise == 0) & (kv_frame == q_frame))
        )
        expected &= seq[:, None] == seq[None, :]
        expected &= (q_frame - kv_frame).abs() <= window_size

        permutation = NPUAttnFunc.permutation
        expected = expected[permutation][:, permutation]
        torch.testing.assert_close(~NPUAttnFunc.attention_mask, expected)

        ordered_seq = seq[permutation]
        text_seq = torch.arange(batch_size).repeat_interleave(512)
        expected_cross = ordered_seq[:, None] == text_seq[None, :]
        torch.testing.assert_close(
            ~NPUAttnFunc.cross_attention_mask, expected_cross
        )
        self.assertEqual(
            NPUAttnFunc.full_sequence_length,
            len(seq) + padded_length,
        )


if __name__ == "__main__":
    unittest.main()
