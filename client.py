import torch
from collections import OrderedDict
from model.utils import norm
from model.utils.utils import AverageMeter
from torchvision.utils import save_image
from config.config import config
from model.seg.MUnet import MUnet
from model.seg.UNet import UNet
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.func import functional_call as _functional_call
    _FUNCTIONAL_CALL_STYLE = "torch_func"
except Exception:
    try:
        from torch.nn.utils.stateless import functional_call as _functional_call
        _FUNCTIONAL_CALL_STYLE = "stateless"
    except Exception:
        _functional_call = None
        _FUNCTIONAL_CALL_STYLE = None


stages = config.MODEL.STAGES
midc = config.MODEL.MIDCHANNEL

def build_seg_model(conf):
    model_name = conf.get("model", "UNet").lower()
    if model_name == "munet":
        return MUnet(
            inc=4,
            outc=4,
            midc=midc,
            stages=stages,
            use_t1ce_adapter=bool(conf.get("t1ce_adapter", False)),
            t1ce_index=int(conf.get("t1ce_index", 2)),
            t1ce_adapter_alpha_init=float(conf.get(
                "t1ce_adapter_alpha_init",
                conf.get("t1ce_adapter_alpha", 0.1)
            )),
        )
    if model_name == "unet":
        return UNet(inc=4, outc=4, midc=midc, stages=stages)
    raise ValueError("Unsupported model '{}'. Use 'UNet' or 'MUnet'.".format(conf.get("model")))

class Client(object):

    def __init__(self, conf, train_dataset, criterion, scales, config, logger, c, device, train_size=1):
        self.conf = conf

        self.local_model = build_seg_model(conf)
        self.local_model = nn.DataParallel(self.local_model, config.TRAIN.DEVICES).to(device)

        self.train_dataset = train_dataset

        self.criterion = criterion
        self.scales = scales
        self.config = config
        self.logger = logger
        self.index = c
        self.train_size = train_size

    def _train_step(self, image, labels, optim_seg):
        outs = self.local_model(image)
        loss = self.criterion(outs, labels)
        optim_seg.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.local_model.parameters(), 12)
        optim_seg.step()
        return loss, outs

    def _split_cfs_views(self, cfs_image):
        if cfs_image.dim() == 4:
            return [cfs_image]
        if cfs_image.dim() == 5:
            return [cfs_image[:, view_idx] for view_idx in range(cfs_image.shape[1])]
        raise ValueError("Expected cfs_data with 4 or 5 dims, got {}".format(tuple(cfs_image.shape)))

    def _apply_flat_clip(self, global_model):
        if not self.conf.get("FlatClip", False):
            return
        model_norm = norm.model_norm(global_model, self.local_model)
        if model_norm == 0:
            return
        norm_scale = min(1, self.conf['C'] / model_norm)
        for name, layer in self.local_model.named_parameters():
            global_param = global_model.state_dict()[name].to(layer.device)
            clipped_difference = norm_scale * (layer.data - global_param)
            layer.data.copy_(global_param + clipped_difference)

    def _base_model(self):
        return self.local_model.module if isinstance(self.local_model, nn.DataParallel) else self.local_model

    def _forward_with_fast_weights(self, base_model, fast_weights, image):
        if _functional_call is None:
            raise RuntimeError("BELCFS requires torch.func.functional_call or torch.nn.utils.stateless.functional_call")
        buffers = OrderedDict(base_model.named_buffers())
        if _FUNCTIONAL_CALL_STYLE == "torch_func":
            return _functional_call(base_model, (fast_weights, buffers), (image,), {"return_features": True})
        params_and_buffers = OrderedDict()
        params_and_buffers.update(fast_weights)
        params_and_buffers.update(buffers)
        return _functional_call(base_model, params_and_buffers, (image,), {"return_features": True})

    def _make_fast_weights(self, base_model, inner_loss):
        meta_step_size = self.conf.get("meta_step_size", 1e-3)
        clip_value = self.conf.get("clip_value", 100.0)
        params = OrderedDict(base_model.named_parameters())
        grads = torch.autograd.grad(
            inner_loss,
            tuple(params.values()),
            retain_graph=True,
            create_graph=self.conf.get("bel_second_order", False),
            allow_unused=True,
        )
        fast_weights = OrderedDict()
        for (name, param), grad in zip(params.items(), grads):
            if grad is None:
                fast_weights[name] = param
            else:
                fast_weights[name] = param - meta_step_size * torch.clamp(grad, -clip_value, clip_value)
        return fast_weights

    def _masked_average(self, features, masks):
        if masks.shape[-2:] != features.shape[-2:]:
            masks = F.interpolate(masks, size=features.shape[-2:], mode="nearest")
        masks = masks.to(device=features.device, dtype=features.dtype)
        valid = masks.sum(dim=(-1, -2)) > 0
        denom = masks.sum(dim=(-1, -2)).clamp_min(1.0).unsqueeze(-1)
        pooled = (features.unsqueeze(1) * masks.unsqueeze(2)).sum(dim=(-1, -2)) / denom
        return pooled, valid

    def _supervised_contrastive_loss(self, embeddings, labels, temperature):
        if embeddings.shape[0] < 2 or torch.unique(labels).numel() < 2:
            return embeddings.new_zeros(())
        labels = labels.view(-1, 1)
        positive_mask = torch.eq(labels, labels.T)
        self_mask = torch.eye(embeddings.shape[0], dtype=torch.bool, device=embeddings.device)
        positive_mask = positive_mask & ~self_mask
        valid = positive_mask.sum(dim=1) > 0
        if not torch.any(valid):
            return embeddings.new_zeros(())

        embeddings = F.normalize(embeddings, dim=1)
        logits = torch.matmul(embeddings, embeddings.T) / temperature
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()
        logits = logits.masked_fill(self_mask, -1e9)
        log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
        loss = -(log_prob * positive_mask.to(log_prob.dtype)).sum(dim=1)
        loss = loss / positive_mask.sum(dim=1).clamp_min(1).to(log_prob.dtype)
        return loss[valid].mean()

    def _boundary_contrastive_loss(self, inner_feature, outer_feature, boundary_contour, boundary_bg):
        temperature = self.conf.get("bel_temperature", 0.05)
        inner_contour, valid_contour = self._masked_average(inner_feature, boundary_contour)
        outer_contour, _ = self._masked_average(outer_feature, boundary_contour)
        inner_bg, valid_bg = self._masked_average(inner_feature, boundary_bg)
        outer_bg, _ = self._masked_average(outer_feature, boundary_bg)

        losses = []
        region_count = inner_contour.shape[1]
        for region_idx in range(region_count):
            embeddings = []
            labels = []

            contour_valid = valid_contour[:, region_idx]
            if torch.any(contour_valid):
                contour_count = int(contour_valid.sum().item())
                embeddings.extend([inner_contour[contour_valid, region_idx], outer_contour[contour_valid, region_idx]])
                labels.extend([
                    torch.ones(contour_count, dtype=torch.long, device=inner_feature.device),
                    torch.ones(contour_count, dtype=torch.long, device=inner_feature.device),
                ])

            bg_valid = valid_bg[:, region_idx]
            if torch.any(bg_valid):
                bg_count = int(bg_valid.sum().item())
                embeddings.extend([inner_bg[bg_valid, region_idx], outer_bg[bg_valid, region_idx]])
                labels.extend([
                    torch.zeros(bg_count, dtype=torch.long, device=inner_feature.device),
                    torch.zeros(bg_count, dtype=torch.long, device=inner_feature.device),
                ])

            if embeddings:
                region_embeddings = torch.cat(embeddings, dim=0)
                region_labels = torch.cat(labels, dim=0)
                losses.append(self._supervised_contrastive_loss(region_embeddings, region_labels, temperature))

        if not losses:
            return inner_feature.new_zeros(())
        return torch.stack(losses).mean()

    def _belcfs_train_step(self, image, cfs_image, labels, boundary_contour, boundary_bg, optim_seg):
        base_model = self._base_model()
        inner_outs, inner_feature = base_model(image, return_features=True)
        inner_loss = self.criterion(inner_outs, labels)
        fast_weights = self._make_fast_weights(base_model, inner_loss)

        outer_losses = []
        contrast_losses = []
        for cfs_view in self._split_cfs_views(cfs_image):
            outer_outs, outer_feature = self._forward_with_fast_weights(base_model, fast_weights, cfs_view)
            outer_losses.append(self.criterion(outer_outs, labels))
            contrast_losses.append(self._boundary_contrastive_loss(
                inner_feature,
                outer_feature,
                boundary_contour,
                boundary_bg,
            ))

        outer_loss = torch.stack(outer_losses).mean()
        contrast_loss = torch.stack(contrast_losses).mean()
        outer_weight = self.conf.get("outer_weight", self.conf.get("cfs_weight", 1.0))
        contrast_weight = self.conf.get("bel_weight", 0.1)
        total_loss = inner_loss + outer_weight * outer_loss + contrast_weight * contrast_loss

        optim_seg.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.local_model.parameters(), 12)
        optim_seg.step()
        return inner_loss, outer_loss, contrast_loss, total_loss, inner_outs

    def local_train(self, model, optim ,schedule, device):
        for name, param in model.state_dict().items():
            self.local_model.state_dict()[name].copy_(param.clone().to(self.local_model.state_dict()[name].device))

        optim_seg = optim
        sched_seg = schedule

        print_freq = 10
        lsegs = AverageMeter()
        lcfs = AverageMeter()
        lcont = AverageMeter()
        self.local_model.train()
        method = self.conf.get("method", "FedAvg")
        cfs_weight = self.conf.get("cfs_weight", 1.0)

        for e in range(self.conf["local_epochs"]):
            self.logger.info('learning rate : {}'.format(optim_seg.param_groups[0]['lr']))
            num_iter = self.config.TRAIN.NUM_BATCHES
            for i in range(num_iter):
                data_dict = next(self.train_dataset)
                image = data_dict['data'].to(device)
                cfs_image = data_dict['cfs_data'].to(device)
                labels = data_dict['label']

                labels = [label.to(device) for label in labels]

                if method == "BELCFS":
                    if 'boundary_contour' not in data_dict or 'boundary_bg' not in data_dict:
                        raise RuntimeError("BELCFS requires boundary_contour and boundary_bg from the dataloader")
                    boundary_contour = data_dict['boundary_contour'].to(device)
                    boundary_bg = data_dict['boundary_bg'].to(device)
                    lseg, lcfs_loss, lcont_loss, loss, outs = self._belcfs_train_step(
                        image,
                        cfs_image,
                        labels,
                        boundary_contour,
                        boundary_bg,
                        optim_seg,
                    )
                elif method == "EpisodicCFS":
                    lseg, outs = self._train_step(image, labels, optim_seg)
                    self._apply_flat_clip(model)
                    cfs_losses = []
                    for cfs_view in self._split_cfs_views(cfs_image):
                        cfs_loss, _ = self._train_step(cfs_view, labels, optim_seg)
                        cfs_losses.append(cfs_loss.detach())
                    lcfs_loss = torch.stack(cfs_losses).mean()
                    lcont_loss = torch.zeros_like(lseg)
                    loss = lseg + cfs_weight * lcfs_loss
                else:
                    outs = self.local_model(image)
                    lseg = self.criterion(outs, labels)
                    if method == "CFS":
                        cfs_losses = []
                        for cfs_view in self._split_cfs_views(cfs_image):
                            cfs_outs = self.local_model(cfs_view)
                            cfs_losses.append(self.criterion(cfs_outs, labels))
                        lcfs_loss = torch.stack(cfs_losses).mean()
                        loss = lseg + cfs_weight * lcfs_loss
                    else:
                        lcfs_loss = torch.zeros_like(lseg)
                        loss = lseg
                    lcont_loss = torch.zeros_like(lseg)

                    optim_seg.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.local_model.parameters(), 12)
                    optim_seg.step()

                lsegs.update(lseg.item(), self.config.TRAIN.BATCH_SIZE)
                lcfs.update(lcfs_loss.item(), self.config.TRAIN.BATCH_SIZE)
                lcont.update(lcont_loss.item(), self.config.TRAIN.BATCH_SIZE)
                if i % print_freq == 0:
                    msg = 'client {0} epoch: [{1}][{2}/{3}]\t' \
                          'lseg {lseg.val:.3f} ({lseg.avg:.3f})\t' \
                          'lcfs {lcfs.val:.3f} ({lcfs.avg:.3f})\t' \
                          'lcont {lcont.val:.3f} ({lcont.avg:.3f})\t'.format(
                         self.index, e, i, num_iter,
                         lseg=lsegs, lcfs=lcfs, lcont=lcont,
                     )
                    self.logger.info(msg)
                    bs = image.shape[0]
                    image = torch.cat(torch.split(image, 1, 1))
                    label = torch.cat(torch.split(labels[-1], 1, 1))
                    out = torch.argmax(torch.softmax(outs[-1], 1), dim=1, keepdim=True)
                    out = torch.cat(torch.split(out, 1, 1))
                    save_image(torch.cat([image, label, out], dim=0).data.to(device), f'tmp/train.png', nrow=bs,
                               scale_each=True, normalize=True)
                self._apply_flat_clip(model)
            sched_seg.step()
            print("Client {0} Epoch {1} done." .format(self.index, e))
        if self.conf.get("FlatClip", False):
            diff = dict()
            for name, data in self.local_model.state_dict().items():
                diff[name] = (data - model.state_dict()[name].to(data.device)) * self.conf["lambda"]
            return {k: v.cpu().clone() for k, v in model.state_dict().items()}, diff
        else:
            diff = {k: torch.zeros_like(v).cpu() for k, v in self.local_model.state_dict().items()}
            return {k: v.cpu().clone() for k, v in self.local_model.state_dict().items()}, diff
