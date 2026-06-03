import os
import pickle
import numpy as np
from collections import OrderedDict
from batchgenerators.dataloading.data_loader import SlimDataLoaderBase
from scipy import ndimage

MODALITY_CHANNELS = 4

def crop_or_pad_2d(data, patch_size, center=None):
    patch_size = np.array(patch_size).astype(int)
    _, h, w = data.shape
    if center is None:
        center = np.array([h // 2, w // 2]).astype(int)
    else:
        center = np.array(center).astype(int)

    out = np.zeros((data.shape[0], patch_size[0], patch_size[1]), dtype=data.dtype)
    src_start = center - patch_size // 2
    src_end = src_start + patch_size

    src_h1 = max(src_start[0], 0)
    src_h2 = min(src_end[0], h)
    src_w1 = max(src_start[1], 0)
    src_w2 = min(src_end[1], w)

    dst_h1 = src_h1 - src_start[0]
    dst_h2 = dst_h1 + (src_h2 - src_h1)
    dst_w1 = src_w1 - src_start[1]
    dst_w2 = dst_w1 + (src_w2 - src_w1)

    out[:, dst_h1:dst_h2, dst_w1:dst_w2] = data[:, src_h1:src_h2, src_w1:src_w2]
    return out

def _sample_cfs_lam(lam_min=0.1, lam_max=1.0):
    lam_min = float(lam_min)
    lam_max = float(lam_max)
    if lam_min < 0.0 or lam_max > 1.0 or lam_min > lam_max:
        raise ValueError("CFS lam range must satisfy 0 <= lam_min <= lam_max <= 1")

    eps = 1e-8
    lam_min_i = int(np.ceil(lam_min * 10.0 - eps))
    lam_max_i = int(np.floor(lam_max * 10.0 + eps))
    if lam_min_i > lam_max_i:
        raise ValueError("CFS lam range must include at least one 0.1 step")
    return np.random.randint(lam_min_i, lam_max_i + 1) / 10.0


def low_freq_mutate_np(amp_src, amp_trg, L=0.01, lam=None, lam_min=0.1, lam_max=1.0):
    a_src = np.fft.fftshift(amp_src, axes=(-2, -1))
    a_trg = np.fft.fftshift(amp_trg, axes=(-2, -1))

    _, h, w = a_src.shape
    radius = int(np.floor(np.amin((h, w)) * L))
    c_h = int(np.floor(h / 2.0))
    c_w = int(np.floor(w / 2.0))

    h1 = c_h - radius
    h2 = c_h + radius + 1
    w1 = c_w - radius
    w2 = c_w + radius + 1

    if lam is None:
        lam = _sample_cfs_lam(lam_min=lam_min, lam_max=lam_max)

    a_src[:, h1:h2, w1:w2] = a_src[:, h1:h2, w1:w2] * (1.0 - lam) + a_trg[:, h1:h2, w1:w2] * lam
    return np.fft.ifftshift(a_src, axes=(-2, -1))

def modality_wise_frequency_interpolation(src_img, trg_img, L=0.01, lam_min=0.1, lam_max=1.0):
    """Apply CFS independently to FLAIR/T1/T1ce/T2 channels."""
    fft_trg = np.fft.fft2(trg_img, axes=(-2, -1))
    return modality_wise_frequency_interpolation_with_amp(
        src_img,
        np.abs(fft_trg),
        L=L,
        lam_min=lam_min,
        lam_max=lam_max,
    )


def modality_wise_frequency_interpolation_with_amp(src_img, amp_trg, L=0.01, lam_min=0.1, lam_max=1.0):
    fft_src = np.fft.fft2(src_img, axes=(-2, -1))
    amp_src, pha_src = np.abs(fft_src), np.angle(fft_src)
    amp_src = low_freq_mutate_np(amp_src, amp_trg, L=L, lam_min=lam_min, lam_max=lam_max)
    fft_mutated = amp_src * np.exp(1j * pha_src)
    image = np.real(np.fft.ifft2(fft_mutated, axes=(-2, -1)))
    return np.clip(image, 0.0, 1.0).astype(np.float32)


def build_brats_boundary_masks(label, erosion_iter=1, dilation_iter=5):
    label_2d = label[0] if label.ndim == 3 else label
    region_masks = [
        label_2d > 0,
        label_2d >= 2,
        label_2d == 3,
    ]

    contours = []
    backgrounds = []
    for mask in region_masks:
        if np.any(mask):
            eroded = ndimage.binary_erosion(mask, iterations=erosion_iter, border_value=0)
            dilated = ndimage.binary_dilation(mask, iterations=dilation_iter, border_value=0)
            contour = np.logical_and(mask, np.logical_not(eroded))
            background = np.logical_and(dilated, np.logical_not(mask))
        else:
            contour = np.zeros_like(label_2d, dtype=bool)
            background = np.zeros_like(label_2d, dtype=bool)
        contours.append(contour.astype(np.float32))
        backgrounds.append(background.astype(np.float32))

    return np.stack(contours, axis=0), np.stack(backgrounds, axis=0)


_FREQ_MEAN_CACHE = {}

def compute_client_mean_amp(dataset, patch_size, max_slices=0):
    case_paths = tuple(item['path'] for item in dataset.values())
    cache_key = (case_paths, tuple(int(v) for v in patch_size), int(max_slices))
    if cache_key in _FREQ_MEAN_CACHE:
        return _FREQ_MEAN_CACHE[cache_key]

    slice_refs = []
    for data_path in case_paths:
        data = np.load(data_path, allow_pickle=True, mmap_mode='r')
        for slice_idx in range(data.shape[1]):
            slice_refs.append((data_path, slice_idx))

    if max_slices and max_slices > 0 and len(slice_refs) > max_slices:
        indices = np.linspace(0, len(slice_refs) - 1, int(max_slices)).round().astype(int)
        slice_refs = [slice_refs[idx] for idx in indices]

    mean_amp = None
    count = 0
    current_path = None
    current_data = None
    for data_path, slice_idx in slice_refs:
        if data_path != current_path:
            current_data = np.load(data_path, allow_pickle=True, mmap_mode='r')
            current_path = data_path
        image = crop_or_pad_2d(current_data[:-1, slice_idx].astype(np.float32), patch_size)
        amp = np.abs(np.fft.fft2(image, axes=(-2, -1))).astype(np.float32)
        if mean_amp is None:
            mean_amp = np.zeros_like(amp, dtype=np.float32)
        count += 1
        mean_amp += (amp - mean_amp) / float(count)

    if mean_amp is None:
        mean_amp = np.zeros((MODALITY_CHANNELS, int(patch_size[0]), int(patch_size[1])), dtype=np.float32)
    _FREQ_MEAN_CACHE[cache_key] = mean_amp.astype(np.float32)
    return _FREQ_MEAN_CACHE[cache_key]

class DataLoader2D(SlimDataLoaderBase):
    def __init__(self, data, batch_size, patch_size, max_size, cfs_peers=None, cfs_l=0.01,
                 cfs_views=1, cfs_view_mode='random', cfs_freq_strategy='random_sample',
                 cfs_peer_mean_amps=None, cfs_lam_min=0.1, cfs_lam_max=1.0):
        super().__init__(data, batch_size, None)
        self.oversample_foreground_percent = 1/3
        self.patch_size = patch_size
        self.batch_size = batch_size
        self.max_size = max_size
        self.cfs_peers = cfs_peers or []
        self.cfs_l = cfs_l
        self.cfs_views = max(1, int(cfs_views))
        self.cfs_view_mode = cfs_view_mode
        self.cfs_freq_strategy = cfs_freq_strategy
        self.cfs_peer_mean_amps = cfs_peer_mean_amps or []
        self.cfs_lam_min = cfs_lam_min
        self.cfs_lam_max = cfs_lam_max

    def _load_source_patch(self, name, force_fg):
        data = np.load(self._data[name]['path'], allow_pickle=True)
        if force_fg and len(self._data[name]['locs']) > 0:
            locs = self._data[name]['locs']
            cls = np.random.choice(list(locs.keys()))
            indices = locs[cls][:, 0]
            sel_idx = np.random.choice(np.unique(indices))
            data = data[:, sel_idx]
            loc = locs[cls][indices == sel_idx]
            center = loc[np.random.choice(len(loc))][1:]
        else:
            sel_idx = np.random.choice(data.shape[1])
            data = data[:, sel_idx]
            center = np.array(data.shape[1:]) // 2
        return crop_or_pad_2d(data, self.patch_size, center=center)

    def _load_target_image_patch(self, peer_data=None):
        if peer_data is None:
            if len(self.cfs_peers) == 0:
                return None
            peer_data = self.cfs_peers[np.random.choice(len(self.cfs_peers))]
        if len(peer_data) == 0:
            return None
        target_name = np.random.choice(list(peer_data.keys()))
        data = np.load(peer_data[target_name]['path'], allow_pickle=True)
        sel_idx = np.random.choice(data.shape[1])
        data = data[:, sel_idx]
        center = np.array(data.shape[1:]) // 2
        return crop_or_pad_2d(data[:-1], self.patch_size, center=center)

    def _select_peer_indices(self):
        if self.cfs_view_mode == 'all_peers':
            return list(range(len(self.cfs_peers)))
        if self.cfs_view_mode == 'random':
            return [int(np.random.choice(len(self.cfs_peers))) for _ in range(self.cfs_views)]
        raise ValueError("Unsupported cfs_view_mode '{}'. Use 'random' or 'all_peers'.".format(self.cfs_view_mode))

    def _build_cfs_views(self, image):
        if len(self.cfs_peers) == 0:
            return [image.copy()]

        views = []
        for peer_idx in self._select_peer_indices():
            if self.cfs_freq_strategy == 'random_sample':
                target = self._load_target_image_patch(self.cfs_peers[peer_idx])
                if target is None:
                    views.append(image.copy())
                else:
                    views.append(modality_wise_frequency_interpolation(
                        image,
                        target,
                        L=self.cfs_l,
                        lam_min=self.cfs_lam_min,
                        lam_max=self.cfs_lam_max,
                    ))
            elif self.cfs_freq_strategy == 'mean_amp':
                if peer_idx >= len(self.cfs_peer_mean_amps) or self.cfs_peer_mean_amps[peer_idx] is None:
                    views.append(image.copy())
                else:
                    views.append(modality_wise_frequency_interpolation_with_amp(
                        image,
                        self.cfs_peer_mean_amps[peer_idx],
                        L=self.cfs_l,
                        lam_min=self.cfs_lam_min,
                        lam_max=self.cfs_lam_max,
                    ))
            else:
                raise ValueError("Unsupported cfs_freq_strategy '{}'. Use 'random_sample' or 'mean_amp'.".format(
                    self.cfs_freq_strategy
                ))

        if len(views) == 0:
            views.append(image.copy())
        return views

    def generate_train_batch(self):
        # random select data
        bs = 0
        if self.batch_size > self.max_size:
            bs = self.max_size
        else:
            bs = self.batch_size
        sels = np.random.choice(list(self._data.keys()), bs, True)
        # read data, form slice
        images, cfs_images, labels = [], [], []
        boundary_contours, boundary_bgs = [], []
        for i, name in enumerate(sels):
            if i < round(bs * (1 - self.oversample_foreground_percent)):
                force_fg = False
            else:
                force_fg = True
            data = self._load_source_patch(name, force_fg)
            image = data[:-1].astype(np.float32)
            cfs_image = np.stack(self._build_cfs_views(image), axis=0)
            label = data[-1:]
            boundary_contour, boundary_bg = build_brats_boundary_masks(label)
            images.append(image)
            cfs_images.append(cfs_image)
            labels.append(label)
            boundary_contours.append(boundary_contour)
            boundary_bgs.append(boundary_bg)
        image = np.stack(images)
        cfs_image = np.stack(cfs_images)
        if cfs_image.shape[1] == 1:
            cfs_image = cfs_image[:, 0]
        label = np.stack(labels)
        boundary_contour = np.stack(boundary_contours)
        boundary_bg = np.stack(boundary_bgs)
        return {
            'data': image,
            'cfs_data': cfs_image,
            'label': label,
            'boundary_contour': boundary_contour,
            'boundary_bg': boundary_bg,
        }

def _build_case_dict(config, client_name, case_names):
    dataset = OrderedDict()
    for name in case_names:
        dataset[name] = OrderedDict()
        dataset[name]['client'] = client_name
        dataset[name]['path'] = os.path.join(config.DATASET.ROOT, client_name, name + '.npy')
        with open(os.path.join(config.DATASET.ROOT, client_name, name + ".pkl"), 'rb') as f:
            dataset[name]['locs'] = pickle.load(f)
    return dataset

def get_trainloader(config, num_clients, exclude_clients=None):
    with open(os.path.join(config.SPLIT.ROOT, 'split_data.pkl'), 'rb') as f:
        splits = pickle.load(f)

    if 'clients' not in splits:
        raise RuntimeError('split_data.pkl must contain client-aware splits. Run make_data.py first.')

    exclude_clients = set(exclude_clients or [])
    client_names = [name for name in splits['clients'].keys() if name not in exclude_clients]
    client_names = client_names[:num_clients]
    client_datasets = []
    for client_name in client_names:
        train_cases = splits['clients'][client_name]['train']
        client_datasets.append(_build_case_dict(config, client_name, train_cases))

    cfs_l = getattr(config.TRAIN, 'CFS_L', 0.01)
    cfs_views = getattr(config.TRAIN, 'CFS_VIEWS', 1)
    cfs_view_mode = getattr(config.TRAIN, 'CFS_VIEW_MODE', 'random')
    cfs_freq_strategy = getattr(config.TRAIN, 'CFS_FREQ_STRATEGY', 'random_sample')
    cfs_mean_max_slices = getattr(config.TRAIN, 'CFS_MEAN_MAX_SLICES', 0)
    cfs_lam_min = getattr(config.TRAIN, 'CFS_LAM_MIN', 0.1)
    cfs_lam_max = getattr(config.TRAIN, 'CFS_LAM_MAX', 1.0)

    client_mean_amps = [None] * len(client_datasets)
    if cfs_freq_strategy == 'mean_amp':
        client_mean_amps = [
            compute_client_mean_amp(dataset, config.TRAIN.PATCH_SIZE, max_slices=cfs_mean_max_slices)
            for dataset in client_datasets
        ]

    dataloader_list = []
    for idx, dataset in enumerate(client_datasets):
        peer_indices = [j for j in range(len(client_datasets)) if j != idx]
        peers = [client_datasets[j] for j in peer_indices]
        peer_mean_amps = [client_mean_amps[j] for j in peer_indices]
        dataloader_list.append(
            DataLoader2D(
                dataset,
                config.TRAIN.BATCH_SIZE,
                config.TRAIN.PATCH_SIZE,
                max(1, len(dataset)),
                cfs_peers=peers,
                cfs_l=cfs_l,
                cfs_views=cfs_views,
                cfs_view_mode=cfs_view_mode,
                cfs_freq_strategy=cfs_freq_strategy,
                cfs_peer_mean_amps=peer_mean_amps,
                cfs_lam_min=cfs_lam_min,
                cfs_lam_max=cfs_lam_max
            )
        )
    return dataloader_list
