from .imagenet import ImageNetData, IMAGENET_TRANSFORMS, IMAGENET_TRANSFORMS_192X192
from .sine_gratings import SineGrating2019
from .floc import fLocData
from .retinal_waves import RetinalWaveData, DEFAULT_RWAVE_DIRS
from .noise import NoiseImages, NOISE_TRANSFORMS
from .nsd import NSDImages, NSD_TRANSFORMS
from .shaders21k import Shaders21k
from .flat_image import FlatImageDataset

import torchvision
from spacetorch import paths

DEFAULT_TRANSFORMS = torchvision.transforms.Compose(
    [
        torchvision.transforms.ToPILImage(),
        torchvision.transforms.Resize(224),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ]
)

DEFAULT_TRANSFORMS_192x192 = torchvision.transforms.Compose(
    [
        torchvision.transforms.ToPILImage(),
        torchvision.transforms.Resize(192),
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ]
)

SHADER_TRANSFORMS = torchvision.transforms.Compose([
    torchvision.transforms.Resize(224),
    torchvision.transforms.ToTensor(),
    torchvision.transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


_DATASETS = {
    "SineGrating2019": (
        SineGrating2019,
        (paths.SINE_GRATING_2019_DIR, DEFAULT_TRANSFORMS),
    ),
    "SineGrating2019_192x192": (
        SineGrating2019,
        (paths.SINE_GRATING_2019_DIR, DEFAULT_TRANSFORMS_192x192),
    ),
    "fLoc": (fLocData, (paths.FLOC_DIR, DEFAULT_TRANSFORMS)),
    "fLoc192x192": (fLocData, (paths.FLOC_DIR, DEFAULT_TRANSFORMS_192x192)),
    "NSD": (NSDImages, (paths.NSD_PATH, NSD_TRANSFORMS)),
    "ImageNet": (
        ImageNetData,
        (paths.DEFAULT_IMAGENET_VAL_DIR, IMAGENET_TRANSFORMS),
    ),
    "ImageNet192x192": (
        ImageNetData,
        (paths.DEFAULT_IMAGENET_VAL_DIR, IMAGENET_TRANSFORMS_192X192),
    ),
    "ImageNet_train": (
        ImageNetData,
        (paths.DEFAULT_IMAGENET_TRAIN_DIR, IMAGENET_TRANSFORMS),
    ),
    "RetinalWaves": (RetinalWaveData, (DEFAULT_RWAVE_DIRS, DEFAULT_TRANSFORMS)),
    "noise": (NoiseImages, (640, NOISE_TRANSFORMS)),

    "mixup_good_100k_seed1" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_100k_seed1", SHADER_TRANSFORMS)),
    "mixup_good_100k_seed2" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_100k_seed2", SHADER_TRANSFORMS)),
    "mixup_good_100k_seed3" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_100k_seed3", SHADER_TRANSFORMS)),
    "mixup_good_10k_seed1" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_10k_seed1", SHADER_TRANSFORMS)),
    "mixup_good_10k_seed2" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_10k_seed2", SHADER_TRANSFORMS)),
    "mixup_good_10k_seed3" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_10k_seed3", SHADER_TRANSFORMS)),
    "mixup_good_10k_seed4" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_10k_seed4", SHADER_TRANSFORMS)),
    "mixup_good_10k_seed5" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_10k_seed5", SHADER_TRANSFORMS)),
    "mixup_good_1k_seed1" : (Shaders21k, ("/data2/seojinl/", "mixup_good_1k_seed1", SHADER_TRANSFORMS)),
    "imagenet_1000": (FlatImageDataset, ("/data2/seojinl/imagenet_1000", IMAGENET_TRANSFORMS)),
    "cappell_1000": (FlatImageDataset, ("/ccn2/u/seojinl/cappell_1000", SHADER_TRANSFORMS)),
    "mixup_good_1k_seed2" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_1k_seed2", SHADER_TRANSFORMS)),
    "mixup_good_1k_seed3" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_1k_seed3", SHADER_TRANSFORMS)),
    "mixup_good_1k_seed4" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_1k_seed4", SHADER_TRANSFORMS)),
    "mixup_good_1k_seed5" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_good_1k_seed5", SHADER_TRANSFORMS)),
    "mixup_1k_clean" : (Shaders21k, ("/data/seojinl/datasets/", "mixup_1k_clean", SHADER_TRANSFORMS)),
    
    "shaders_good_10k_seed1" : (Shaders21k, ("/data/seojinl/datasets/", "shaders_good_10k_seed1", SHADER_TRANSFORMS)),
    "shaders_good_10k_seed2" : (Shaders21k, ("/data/seojinl/datasets/", "shaders_good_10k_seed2", SHADER_TRANSFORMS)),
    "shaders_good_10k_seed3" : (Shaders21k, ("/data/seojinl/datasets/", "shaders_good_10k_seed3", SHADER_TRANSFORMS)),
    "shaders_good_10k_seed4" : (Shaders21k, ("/data/seojinl/datasets/", "shaders_good_10k_seed4", SHADER_TRANSFORMS)),
    "shaders_good_10k_seed5" : (Shaders21k, ("/data/seojinl/datasets/", "shaders_good_10k_seed5", SHADER_TRANSFORMS)),
    "shaders_good_1k_seed1" : (Shaders21k, ("/data/seojinl/datasets/", "shaders_good_1k_seed1", SHADER_TRANSFORMS)),
    "shaders_good_1k_seed2" : (Shaders21k, ("/data/seojinl/datasets/", "shaders_good_1k_seed2", SHADER_TRANSFORMS)),
    "shaders_good_1k_seed3" : (Shaders21k, ("/data/seojinl/datasets/", "shaders_good_1k_seed3", SHADER_TRANSFORMS)),
    "shaders_good_1k_seed4" : (Shaders21k, ("/data/seojinl/datasets/", "shaders_good_1k_seed4", SHADER_TRANSFORMS)),
    "shaders_good_1k_seed5" : (Shaders21k, ("/data/seojinl/datasets/", "shaders_good_1k_seed5", SHADER_TRANSFORMS)),

    "CappellRetWave_1c_1k" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_1c_1k", SHADER_TRANSFORMS)),
    "CappellRetWave_1c_1k_color" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_1c_1k_color", SHADER_TRANSFORMS)),
    "CappellRetWave_1c_10k" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_1c_10k", SHADER_TRANSFORMS)),
    "CappellRetWave_1c_10k_color" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_1c_10k_color", SHADER_TRANSFORMS)),
    "CappellRetWave_10c_1k" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_10c_1k", SHADER_TRANSFORMS)),
    "CappellRetWave_10c_1k_color" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_10c_1k_color", SHADER_TRANSFORMS)),
    "CappellRetWave_100c_1k" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_100c_1k", SHADER_TRANSFORMS)),
    "CappellRetWave_100c_1k_color" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_100c_1k_color", SHADER_TRANSFORMS)),
    "CappellRetWave_10c_10k" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_10c_10k", SHADER_TRANSFORMS)),
    "CappellRetWave_10c_10k_color" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_10c_10k_color", SHADER_TRANSFORMS)),
    "CappellRetWave_100c_10k" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_100c_10k", SHADER_TRANSFORMS)),
    "CappellRetWave_100c_10k_color" : (Shaders21k, ("/ccn2/u/seojinl/datasets/dataset/datasets", "CappellRetWave_10c_10k_color", SHADER_TRANSFORMS)),
    "KimRetWave_thin": (
       Shaders21k,
        ("/ccn2/u/seojinl/datasets/dataset/datasets/rwave_python_images", "big_retina_ad_01", SHADER_TRANSFORMS),
    ),
    "KimRetWave_thick": (
        Shaders21k,
        ("/ccn2/u/seojinl/datasets/dataset/datasets/rwave_python_images", "big_retina_ad_02", SHADER_TRANSFORMS),
    ),
    "KimRetWave_thin_merged": (
        Shaders21k,
        ("/ccn2/u/seojinl/datasets/dataset/datasets", "KimRetWave_thin_merged", SHADER_TRANSFORMS),
    ),
    "KimRetWave_thick_merged": (
        Shaders21k,
        ("/ccn2/u/seojinl/datasets/dataset/datasets", "KimRetWave_thick_merged", SHADER_TRANSFORMS),
    ),
    "KimRetWave_combined_merged": (
        Shaders21k,
        ("/ccn2/u/seojinl/datasets/dataset/datasets", "KimRetWave_combined_merged", SHADER_TRANSFORMS),
    ),
}


class DatasetRegistry:
    def __init__(self):
        self._DATASETS = _DATASETS

    @staticmethod
    def get(dataset_name: str):
        dataset = _DATASETS.get(dataset_name)
        if dataset is None:
            raise ValueError(
                f"Sorry, {dataset_name} not in registry. Try one of {_DATASETS.keys()}"
            )
        dataset_cls, dataset_args = dataset
        return dataset_cls(*dataset_args)

    @staticmethod
    def list() -> None:
        """
        Print all datasets in the registry
        """
        print("Available datasets:")
        for dataset in _DATASETS:
            print(f"\t {dataset}")
