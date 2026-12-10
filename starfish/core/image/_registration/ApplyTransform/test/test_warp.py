from copy import deepcopy

import numpy as np
from skimage.transform import SimilarityTransform

from starfish import data
from starfish.core.image import Filter
from starfish.core.image._registration.ApplyTransform.warp import Warp
from starfish.core.image._registration.LearnTransform.translation import Translation
from starfish.core.image._registration.transforms_list import TransformsList
from starfish.core.imagestack.imagestack import ImageStack
from starfish.core.types import Axes, TransformType

expected_registered_values = np.array(
    [[0.090654, 0.090593, 0.091554, 0.091661, 0.089967, 0.094072, 0.097398,
      0.099046, 0.100969, 0.112108],
     [0.09926, 0.096925, 0.096269, 0.097002, 0.095842, 0.097704, 0.09984,
      0.101457, 0.105455, 0.106004],
     [0.109834, 0.103609, 0.102693, 0.099931, 0.098222, 0.10074, 0.10251,
      0.103838, 0.106874, 0.113451],
     [0.12369, 0.112428, 0.111482, 0.10631, 0.106203, 0.104753, 0.106706,
      0.105013, 0.10811, 0.11371],
     [0.141802, 0.129946, 0.124285, 0.120928, 0.115908, 0.110735, 0.110735,
      0.107454, 0.109468, 0.109255],
     [0.147326, 0.14464, 0.141436, 0.132845, 0.124071, 0.121828, 0.118074,
      0.112306, 0.109163, 0.109483],
     [0.145296, 0.150362, 0.15082, 0.140337, 0.133806, 0.1299, 0.120592,
      0.114046, 0.115496, 0.111666],
     [0.131121, 0.145525, 0.150011, 0.146609, 0.137407, 0.129198, 0.127306,
      0.118029, 0.116594, 0.111559],
     [0.126482, 0.132372, 0.142596, 0.149538, 0.144701, 0.137469, 0.125353,
      0.121996, 0.117342, 0.118273],
     [0.122866, 0.126543, 0.133669, 0.145418, 0.150515, 0.140139, 0.129992,
      0.124605, 0.120867, 0.121889]], dtype=np.float32)

expected_registered_values_with_phase_normalization = np.array(
    [[0.085832, 0.085084, 0.086229, 0.08687, 0.089662, 0.092256,
      0.099474, 0.099489, 0.11017, 0.122408],
     [0.090654, 0.090593, 0.091554, 0.091661, 0.089967, 0.094072,
      0.097398, 0.099046, 0.100969, 0.112108],
     [0.09926, 0.096925, 0.096269, 0.097002, 0.095842, 0.097704,
      0.09984, 0.101457, 0.105455, 0.106004],
     [0.109834, 0.103609, 0.102693, 0.099931, 0.098222, 0.10074,
      0.10251, 0.103838, 0.106874, 0.113451],
     [0.12369, 0.112428, 0.111482, 0.10631, 0.106203, 0.104753,
      0.106706, 0.105013, 0.10811, 0.11371],
     [0.141802, 0.129946, 0.124285, 0.120928, 0.115908, 0.110735,
      0.110735, 0.107454, 0.109468, 0.109255],
     [0.147326, 0.14464, 0.141436, 0.132845, 0.124071, 0.121828,
      0.118074, 0.112306, 0.109163, 0.109483],
     [0.145296, 0.150362, 0.15082, 0.140337, 0.133806, 0.1299,
      0.120592, 0.114046, 0.115496, 0.111666],
     [0.131121, 0.145525, 0.150011, 0.146609, 0.137408, 0.129198,
      0.127306, 0.118029, 0.116594, 0.111559],
     [0.126482, 0.132372, 0.142596, 0.149538, 0.144701, 0.137469,
      0.125353, 0.121996, 0.117342, 0.118273]], dtype=np.float32)


def test_calculate_translation_transforms_and_apply():
    exp = data.ISS(use_test_data=True)
    stack = exp.fov().get_image('primary')
    reference_stack = exp.fov().get_image('dots')
    translation = Translation(reference_stack=reference_stack, axes=Axes.ROUND)
    # Calculate max_proj accrss
    mp = Filter.Reduce((Axes.CH, Axes.ZPLANE)).run(stack)
    transform_list = translation.run(mp)
    apply_transform = Warp()
    warped_stack = apply_transform.run(stack=stack, transforms_list=transform_list)
    assert np.allclose(
        expected_registered_values,
        warped_stack.xarray[2, 2, 0, 40:50, 40:50])

def test_calculate_translation_transforms_and_apply_with_phase_normalization():
    exp = data.ISS(use_test_data=True)
    stack = exp.fov().get_image('primary')
    reference_stack = exp.fov().get_image('dots')
    translation = Translation(reference_stack=reference_stack, axes=Axes.ROUND,
                              normalization="phase")
    mp = Filter.Reduce((Axes.CH, Axes.ZPLANE)).run(stack)
    transform_list = translation.run(mp)
    apply_transform = Warp()
    warped_stack = apply_transform.run(stack=stack, transforms_list=transform_list)
    assert np.allclose(
        expected_registered_values_with_phase_normalization,
        warped_stack.xarray[2, 2, 0, 40:50, 40:50])


def _make_transforms_list() -> TransformsList:
    transforms_list = TransformsList()
    transforms_list.append(
        {Axes.ROUND: 0},
        TransformType.SIMILARITY,
        SimilarityTransform(translation=(0.0, 0.0)),
    )
    transforms_list.append(
        {Axes.ROUND: 1},
        TransformType.SIMILARITY,
        SimilarityTransform(translation=(2.0, 1.0)),
    )
    return transforms_list


def test_warp_does_not_mutate_transforms_list_and_is_reusable():
    primary_data = np.zeros((2, 3, 2, 10, 10), dtype=np.float32)
    primary_data[:, :, :, 5, 5] = 1.0
    primary = ImageStack.from_numpy(primary_data)

    dapi_data = np.zeros((2, 1, 1, 10, 10), dtype=np.float32)
    dapi_data[:, :, :, 5, 5] = 1.0
    dapi = ImageStack.from_numpy(dapi_data)

    transforms_list = _make_transforms_list()
    original_selectors = [deepcopy(sel) for sel, _, _ in transforms_list.transforms]

    warp = Warp()
    warped_primary = warp.run(stack=primary, transforms_list=transforms_list)

    # Selectors must remain unmodified after Warp.run
    assert [sel for sel, _, _ in transforms_list.transforms] == original_selectors

    # Reusing transforms_list on a stack with fewer channels/z-planes must work
    warped_dapi = warp.run(stack=dapi, transforms_list=transforms_list)
    fresh_warped_dapi = warp.run(stack=dapi, transforms_list=_make_transforms_list())
    assert np.allclose(warped_dapi.xarray, fresh_warped_dapi.xarray)
    assert [sel for sel, _, _ in transforms_list.transforms] == original_selectors

    # Reusing transforms_list on another multi-channel stack must warp all channels
    warped_primary_again = warp.run(stack=primary, transforms_list=transforms_list)
    assert np.allclose(warped_primary.xarray, warped_primary_again.xarray)


def test_warp_verbose_does_not_replace_transforms_list():
    stack_data = np.zeros((2, 2, 1, 10, 10), dtype=np.float32)
    stack_data[:, :, :, 5, 5] = 1.0
    stack = ImageStack.from_numpy(stack_data)

    transforms_list = _make_transforms_list()
    warp = Warp()
    warped_first = warp.run(
        stack=stack, transforms_list=transforms_list, in_place=False, verbose=True
    )
    warped_in_place = deepcopy(stack)
    warp.run(
        stack=warped_in_place, transforms_list=transforms_list, in_place=True, verbose=True
    )

    assert isinstance(transforms_list.transforms, list)
    warped_second = warp.run(stack=stack, transforms_list=transforms_list)
    assert np.allclose(warped_first.xarray, warped_in_place.xarray)
    assert np.allclose(warped_first.xarray, warped_second.xarray)
