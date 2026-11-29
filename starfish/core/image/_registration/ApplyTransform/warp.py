from copy import deepcopy
from typing import Iterable, Optional

import numpy as np
import xarray as xr
from skimage import transform
from skimage.transform._geometric import _GeometricTransform
from tqdm import tqdm

from starfish.core.config import StarfishConfig
from starfish.core.image._registration.ApplyTransform._base import ApplyTransformAlgorithm
from starfish.core.image._registration.transforms_list import TransformsList
from starfish.core.imagestack.imagestack import ImageStack
from starfish.core.types import Axes


class Warp(ApplyTransformAlgorithm):
    """
    Applies a list of geometric transformations to an ImageStack using
    :py:func:`skimage.transform.warp`

    Parameters
    ----------
    stack : ImageStack
        Stack to be transformed.
    transforms_list : TransformsList
        The list of skimage transform objects to apply to the ImageStack. See a list of valid
        transform objects at :py:func:`~skimage.transform.warp`
    in_place : bool
        if True, process ImageStack in-place and return None, otherwise return a new stack
    verbose : bool
        if True, report on transformation progress (default = False)


    Returns
    -------
    ImageStack :
        If `in_place` is False, return the results of the transforms as a new stack.
        Otherwise return the original stack.
    """

    def run(self, stack: ImageStack, transforms_list: TransformsList,
            in_place: bool = False, verbose: bool = False, *args, **kwargs) -> Optional[ImageStack]:
        if not in_place:
            # create a copy of the ImageStack, call apply on that stack with in_place=True
            image_stack = deepcopy(stack)
            self.run(image_stack, transforms_list, in_place=True, verbose=verbose, **kwargs)
            return image_stack
        transforms_iter: Iterable = transforms_list.transforms
        if verbose and StarfishConfig().verbose:
            transforms_iter = tqdm(transforms_iter)
        all_axes = {Axes.ROUND, Axes.CH, Axes.ZPLANE}
        for selector, _, transformation_object in transforms_iter:
            other_axes = all_axes - set(selector.keys())
            # iterate through remaining axes
            for axes in stack._iter_axes(other_axes):
                # combine all axes data to select one tile
                tile_selector = {**selector, **axes}
                selected_image, _ = stack.get_slice(tile_selector)
                warped_image = warp(
                    xr.DataArray(selected_image), transformation_object, **kwargs
                ).astype(np.float32)
                stack.set_slice(tile_selector, warped_image)
        return None


def warp(
        image: xr.DataArray,
        transformation_object: _GeometricTransform,
        **kwargs
) -> np.ndarray:
    """
    Wrapper around :py:func:`skimage.transform.warp`. Warps an image according to a
    given coordinate transformation.

    Parameters
    ----------
    image : xr.DataArray
        The image to be transformed
    transformation_object : :py:class:`~skimage.transform._geometric._GeometricTransform`
        The transformation object to apply.

    Returns
    -------
    np.ndarray :
        the warped image.
    """
    return transform.warp(image, transformation_object, **kwargs)
