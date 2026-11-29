"""Tests of missing context frames: the marker, and the code that handles frames."""

import cv2
import numpy as np
import pytest
import torch

from irap_data import ContextWindow, InferenceImageDataset, make_sequence_color_jitter
from irap_data.missing_frames import (compute_frame_presence, make_missing_frame_like,
                                      stack_frames)
from irap_data.tools.viewer.vis_utils import tensor_image_to_uint8_np


def test_missing_frames_are_stacked_as_nan_frames():
    frame = torch.rand(3, 4, 5)
    frames = stack_frames([frame, None, frame])
    assert frames.shape == (3, 3, 4, 5)
    assert frames[1].isnan().all()
    assert torch.equal(frames[0], frame) and torch.equal(frames[2], frame)
    assert compute_frame_presence(frames).tolist() == [True, False, True]
    with pytest.raises(ValueError, match="All 2 frames are missing"):
        stack_frames([None, None])


def test_a_partly_nan_frame_is_neither_present_nor_missing():
    frames = torch.rand(2, 3, 4, 5)
    frames[1, 0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="not only NaN values"):
        compute_frame_presence(frames)


def test_jitter_leaves_missing_frames_and_draws_the_same_for_present_frames():
    jitter = make_sequence_color_jitter()
    frames = torch.rand(2, 3, 8, 8)
    with_missing_frame = torch.cat([frames, make_missing_frame_like(frames[:1])])
    torch.manual_seed(0)
    jittered = jitter(dict(rgb=with_missing_frame))["rgb"]
    torch.manual_seed(0)
    expected = jitter(dict(rgb=frames))["rgb"]
    assert jittered[2].isnan().all()
    assert torch.equal(jittered[:2], expected)

    batch = torch.stack([with_missing_frame, torch.rand(3, 3, 8, 8)])
    jittered_batch = jitter(dict(rgb=batch))["rgb"]
    assert compute_frame_presence(jittered_batch).tolist() == [[True, True, False],
                                                               [True, True, True]]


def test_a_missing_frame_is_drawn_as_a_placeholder():
    images = tensor_image_to_uint8_np(stack_frames([torch.zeros(3, 12, 16), None]))
    assert images.shape == (2, 12, 16, 3)
    assert (images[0] == 0).all()
    assert set(np.unique(images[1])) == {128, 255}
    assert tensor_image_to_uint8_np(torch.ones(3, 12, 16)).shape == (12, 16, 3)


def _make_folder_dataset(folder, image_names, context_window):
    for name in image_names:
        cv2.imwrite(str(folder / f"{name}.png"), np.full((12, 16, 3), 200, dtype=np.uint8))
    return InferenceImageDataset.from_folder(
        folder, context_window=context_window, attr_to_value_to_class_idx={}, class_counts=(),
        input_size=(16, 12))


def test_the_inference_dataset_keeps_the_first_images_with_missing_context(tmp_path):
    image_names = ("a", "b", "c")
    assert len(_make_folder_dataset(tmp_path, image_names, ContextWindow.required((0, -1)))) == 2
    dataset = _make_folder_dataset(tmp_path, image_names,
                                   ContextWindow.optional_except_zero((0, -1)))
    assert [dataset[i]["segment_id"] for i in range(len(dataset))] == ["a", "b", "c"]
    assert compute_frame_presence(dataset[0]["rgb"]).tolist() == [True, False]
    assert compute_frame_presence(dataset[1]["rgb"]).tolist() == [True, True]


def test_the_inference_dataset_rejects_windows_it_cannot_fulfil(tmp_path):
    with pytest.raises(ValueError, match="have no splits"):
        _make_folder_dataset(tmp_path, ("a",),
                             ContextWindow.required((0, -1), in_split_offsets=(-1,)))
    with pytest.raises(ValueError, match="no required offset"):
        _make_folder_dataset(tmp_path, ("a",), ContextWindow((-1,), required_range=range(0)))
    # The image itself is in its own split.
    assert len(_make_folder_dataset(
        tmp_path, ("a",), ContextWindow.required((0,), in_split_offsets=(0,)))) == 1
