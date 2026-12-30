from typing import List, Literal, Optional, Tuple, Union, overload
import random
from copy import copy
import torch
from kandinsky3d.ops.rope import fused_ops
from kandinsky3d.runtime.order import calc_order_partition, calc_mixed_partition
from kandinsky3d.runtime.flash_attn_backend import flash_backend, windowed_sdpa


_vae_flash_pref = flash_backend("VAE")
_vae_use_sdpa = _vae_flash_pref in ("sdpa", "kandi")


class SparseTensor:
    """

    Parameters:
    - feats (torch.Tensor): Features of the sparse tensor.
    - coords (torch.Tensor): Coordinates of the sparse tensor.
    - shape (torch.Size): Shape of the sparse tensor.
    - layout (List[slice]): Layout of the sparse tensor for each batch

    NOTE:
    - Data corresponding to a same batch should be contiguous.
    - Coords should be in [0, 1023]
    """

    def __init__(
        self,
        feats: torch.Tensor,
        coords: torch.Tensor,
        shape: Optional[torch.Size] = None,
        layout: Optional[List[slice]] = None,
    ):
        if shape is None:
            shape = self.__cal_shape(feats, coords)
        if layout is None:
            layout = self.__cal_layout(coords, shape[0])
        self.feats = feats
        self.coords = coords
        self._shape = shape
        self._layout = layout
        self._scale = (1024, 1024, 1024)
        self._spatial_cache = {}

    def __cal_shape(self, feats, coords):
        shape = []
        shape.append(coords[:, 0].max().item() + 1)
        shape.extend([*feats.shape[1:]])
        return torch.Size(shape)

    def __cal_layout(self, coords, batch_size):
        seq_len = torch.bincount(coords[:, 0], minlength=batch_size)
        offset = torch.cumsum(seq_len, dim=0)
        layout = [
            slice((offset[i] - seq_len[i]).item(), offset[i].item())
            for i in range(batch_size)
        ]
        return layout

    @property
    def shape(self) -> torch.Size:
        return self._shape

    def dim(self) -> int:
        return len(self.shape)

    @property
    def layout(self) -> List[slice]:
        return self._layout

    @property
    def dtype(self):
        return self.feats.dtype

    @property
    def device(self):
        return self.feats.device

    @overload
    def to(self, dtype: torch.dtype) -> "SparseTensor": ...

    @overload
    def to(
        self,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> "SparseTensor": ...

    def to(self, *args, **kwargs) -> "SparseTensor":
        device = None
        dtype = None
        if len(args) == 2:
            device, dtype = args
        elif len(args) == 1:
            if isinstance(args[0], torch.dtype):
                dtype = args[0]
            else:
                device = args[0]
        if "dtype" in kwargs:
            assert dtype is None, "to() received multiple values for argument 'dtype'"
            dtype = kwargs["dtype"]
        if "device" in kwargs:
            assert device is None, "to() received multiple values for argument 'device'"
            device = kwargs["device"]

        new_feats = self.feats.to(device=device, dtype=dtype)
        new_coords = self.coords.to(device=device)
        return self.replace(new_feats, new_coords)

    def type(self, dtype):
        new_feats = self.feats.type(dtype)
        return self.replace(new_feats)


    def replace(
        self, feats: torch.Tensor, coords: Optional[torch.Tensor] = None
    ) -> "SparseTensor":
        new_tensor = copy(self)
        new_tensor.feats = feats
        if coords is not None:
            new_tensor.coords = coords
        new_tensor._shape = torch.Size((self.shape[0], *feats.shape[1:]))
        return new_tensor

    @staticmethod
    def full(aabb, dim, value, dtype=torch.float32, device=None) -> "SparseTensor":
        N, C = dim
        x = torch.arange(aabb[0], aabb[3] + 1)
        y = torch.arange(aabb[1], aabb[4] + 1)
        z = torch.arange(aabb[2], aabb[5] + 1)
        coords = torch.stack(torch.meshgrid(x, y, z, indexing="ij"), dim=-1).reshape(
            -1, 3
        )
        coords = torch.cat(
            [
                torch.arange(N).view(-1, 1).repeat(1, coords.shape[0]).view(-1, 1),
                coords.repeat(N, 1),
            ],
            dim=1,
        ).to(dtype=torch.int32, device=device)
        feats = torch.full((coords.shape[0], C), value, dtype=dtype, device=device)
        return SparseTensor(feats=feats, coords=coords)

    def __merge_sparse_cache(self, other: "SparseTensor") -> dict:
        new_cache = {}
        for k in set(
            list(self._spatial_cache.keys()) + list(other._spatial_cache.keys())
        ):
            if k in self._spatial_cache:
                new_cache[k] = self._spatial_cache[k]
            if k in other._spatial_cache:
                if k not in new_cache:
                    new_cache[k] = other._spatial_cache[k]
                else:
                    new_cache[k].update(other._spatial_cache[k])
        return new_cache

    def __neg__(self) -> "SparseTensor":
        return self.replace(-self.feats)

    def __elemwise__(
        self, other: Union[torch.Tensor, "SparseTensor"], op: callable
    ) -> "SparseTensor":
        if isinstance(other, torch.Tensor):
            try:
                other = torch.broadcast_to(other, self.shape)
                other = sparse_batch_broadcast(self, other)
            except:
                pass
        if isinstance(other, SparseTensor):
            other = other.feats
        new_feats = op(self.feats, other)
        new_tensor = self.replace(new_feats)
        if isinstance(other, SparseTensor):
            new_tensor._spatial_cache = self.__merge_sparse_cache(other)
        return new_tensor

    def __add__(
        self, other: Union[torch.Tensor, "SparseTensor", float]
    ) -> "SparseTensor":
        return self.__elemwise__(other, torch.add)

    def __radd__(
        self, other: Union[torch.Tensor, "SparseTensor", float]
    ) -> "SparseTensor":
        return self.__elemwise__(other, torch.add)

    def __sub__(
        self, other: Union[torch.Tensor, "SparseTensor", float]
    ) -> "SparseTensor":
        return self.__elemwise__(other, torch.sub)

    def __rsub__(
        self, other: Union[torch.Tensor, "SparseTensor", float]
    ) -> "SparseTensor":
        return self.__elemwise__(other, lambda x, y: torch.sub(y, x))

    def __mul__(
        self, other: Union[torch.Tensor, "SparseTensor", float]
    ) -> "SparseTensor":
        return self.__elemwise__(other, torch.mul)

    def __rmul__(
        self, other: Union[torch.Tensor, "SparseTensor", float]
    ) -> "SparseTensor":
        return self.__elemwise__(other, torch.mul)

    def __truediv__(
        self, other: Union[torch.Tensor, "SparseTensor", float]
    ) -> "SparseTensor":
        return self.__elemwise__(other, torch.div)

    def __rtruediv__(
        self, other: Union[torch.Tensor, "SparseTensor", float]
    ) -> "SparseTensor":
        return self.__elemwise__(other, lambda x, y: torch.div(y, x))

    def __getitem__(self, idx):
        if isinstance(idx, int):
            idx = [idx]
        elif isinstance(idx, slice):
            idx = range(*idx.indices(self.shape[0]))
        elif isinstance(idx, torch.Tensor):
            if idx.dtype == torch.bool:
                assert idx.shape == (
                    self.shape[0],
                ), f"Invalid index shape: {idx.shape}"
                idx = idx.nonzero().squeeze(1)
            elif idx.dtype in [torch.int32, torch.int64]:
                assert len(idx.shape) == 1, f"Invalid index shape: {idx.shape}"
            else:
                raise ValueError(f"Unknown index type: {idx.dtype}")
        else:
            raise ValueError(f"Unknown index type: {type(idx)}")

        coords = []
        feats = []
        for new_idx, old_idx in enumerate(idx):
            coords.append(self.coords[self.layout[old_idx]].clone())
            coords[-1][:, 0] = new_idx
            feats.append(self.feats[self.layout[old_idx]])
        coords = torch.cat(coords, dim=0).contiguous()
        feats = torch.cat(feats, dim=0).contiguous()
        return SparseTensor(feats=feats, coords=coords)

    def register_spatial_cache(self, key, value) -> None:
        """
        Register a spatial cache.
        The spatial cache can be any thing you want to cache.
        The registery and retrieval of the cache is based on current scale.
        """
        scale_key = str(self._scale)
        if scale_key not in self._spatial_cache:
            self._spatial_cache[scale_key] = {}
        self._spatial_cache[scale_key][key] = value

    def get_spatial_cache(self, key=None):
        """
        Get a spatial cache.
        """
        scale_key = str(self._scale)
        cur_scale_cache = self._spatial_cache.get(scale_key, {})
        if key is None:
            return cur_scale_cache
        return cur_scale_cache.get(key, None)


def sparse_batch_broadcast(input: SparseTensor, other: torch.Tensor) -> torch.Tensor:
    """
    Broadcast a 1D tensor to a sparse tensor along the batch dimension then perform an operation.

    Args:
        input (torch.Tensor): 1D tensor to broadcast.
        target (SparseTensor): Sparse tensor to broadcast to.
        op (callable): Operation to perform after broadcasting. Defaults to torch.add.
    """
    coords, feats = input.coords, input.feats
    broadcasted = torch.zeros_like(feats)
    for k in range(input.shape[0]):
        broadcasted[input.layout[k]] = other[k]
    return broadcasted


@torch.no_grad()
@torch.compile()
def calc_window_partition(
    coords: torch.Tensor,
    window_size: Union[int, Tuple[int, ...]],
    shift_window: Union[int, Tuple[int, ...]] = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """
    Calculate serialization and partitioning for a set of coordinates.

    Args:
        tensor (SparseTensor): The input tensor.
        window_size (int): The window size to use.
        shift_window (Tuple[int, ...]): The shift of serialized coordinates.

    Returns:
        (torch.Tensor): Forwards indices.
        (torch.Tensor): Backwards indices.
        (List[int]): Sequence lengths.
        (List[int]): Sequence batch indices.
    """
    DIM = coords.shape[1] - 1
    shift_window = (
        (shift_window,) * DIM if isinstance(shift_window, int) else shift_window
    )
    window_size = (window_size,) * DIM if isinstance(window_size, int) else window_size
    shifted_coords = coords.clone().detach()
    shifted_coords[:, 1:] += torch.tensor(
        shift_window, device=coords.device, dtype=torch.int32
    ).unsqueeze(0)

    MAX_COORDS = shifted_coords[:, 1:].max(dim=0).values.tolist()
    NUM_WINDOWS = [(mc + 1 + ws - 1) // ws for mc, ws in zip(MAX_COORDS, window_size)]
    OFFSET = torch.cumprod(torch.tensor([1] + NUM_WINDOWS[::-1]), dim=0).tolist()[::-1]

    shifted_coords[:, 1:] //= torch.tensor(
        window_size, device=coords.device, dtype=torch.int32
    ).unsqueeze(0)
    shifted_indices = (
        shifted_coords
        * torch.tensor(OFFSET, device=coords.device, dtype=torch.int32).unsqueeze(0)
    ).sum(dim=1)
    fwd_indices = torch.argsort(shifted_indices)
    bwd_indices = torch.empty_like(fwd_indices)
    bwd_indices[fwd_indices] = torch.arange(fwd_indices.shape[0], device=coords.device)
    seq_lens = torch.bincount(shifted_indices)
    seq_batch_indices = (
        torch.arange(seq_lens.shape[0], device=coords.device, dtype=torch.int32)
        // OFFSET[0]
    )
    mask = seq_lens != 0
    seq_lens = seq_lens[mask]
    
    max_len = seq_lens.max().item()
    cu_seqlens = torch.cumsum(
        torch.cat([torch.zeros_like(seq_lens[:1]), seq_lens]), dim=0, dtype=torch.int32,
    )

    return fwd_indices, bwd_indices, cu_seqlens, max_len


def sparse_windowed_sdp(
    qkv: torch.Tensor,
    fwd_indices: torch.Tensor,
    bwd_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    window: int = -1,
) -> torch.Tensor:
    qkv_feats = qkv[fwd_indices]  # [M, 3, H, C]
    if _vae_use_sdpa:
        out = None
        if _vae_flash_pref == "kandi" and cu_seqlens.numel() == 2:
            out = fused_ops().windowed_attention(qkv_feats, window)
        if out is None:
            out = windowed_sdpa(qkv_feats, cu_seqlens, window)
    elif _vae_flash_pref == "fa3":
        import flash_attn_interface
        q, k, v = qkv_feats.unbind(dim=-3)
        out = flash_attn_interface.flash_attn_varlen_func(
            q, k, v, cu_seqlens, cu_seqlens, max_seqlen, max_seqlen, 
            window_size=(window, window),
        )
    else:
        import flash_attn
        out = flash_attn.flash_attn_varlen_qkvpacked_func(
            qkv_feats, cu_seqlens, max_seqlen, 
            window_size=(window, window),
        )
    
    return out[bwd_indices].to(qkv.dtype)


def put_attn_orders(
    x: SparseTensor,
    orders: List[Literal["full", "swin", "swin_shift", "z", "zt", "h", "ht", "xdiv", "xmod", "zdiv", "zmod", "hdiv", "hmod"]] = ("swin", "swin_shift"),
    **order_kwargs
):
    
    if order_kwargs.get("shuffle", False):
        random.shuffle(orders)
    
    for order_idx, order in enumerate(orders):
        
        if order == "full":
            fwd_indices = bwd_indices = torch.arange(
                len(x.coords), device=x.device, dtype=torch.long
            )  # already batched
            seq_lens = [lay.stop - lay.start for lay in x.layout]
            max_len = max(seq_lens)
            cu_seqlens = torch.cumsum(torch.tensor([0] + seq_lens, device=x.device, dtype=torch.int32), dim=0, dtype=torch.int32)
        elif order in ("swin", "swin_shift"):
            window_size = order_kwargs.get("window_size", 8)
            fwd_indices, bwd_indices, cu_seqlens, max_len = calc_window_partition(x.coords, window_size, window_size // 2 * int(order == "swin_shift"))
        elif order in ("z", "zt", "h", "ht", "z1", "zt1", "h1", "ht1"):
            patch_size = order_kwargs.get("patch_size", 1024)
            fwd_indices, bwd_indices, cu_seqlens, max_len = calc_order_partition(
                x.coords, [lay.stop - lay.start for lay in x.layout],
                mode=order,
                patch_size=patch_size,
                adj_first=order_kwargs.get("adj_first", False),
                sliding=order_kwargs.get("sliding", False),
            )
        elif order in ("zmod", "zdiv", "xmod", "xdiv", "hmod", "hdiv"):
            bucket_size = order_kwargs.get("bucket_size", 1 << 9)
            global_size = order_kwargs.get("global_size", 1 << 9)
            fwd_indices, bwd_indices, cu_seqlens, max_len = calc_mixed_partition(
                x.coords, [lay.stop - lay.start for lay in x.layout],
                mode=order,
                bucket_size=bucket_size, global_size=global_size
            )
        
        x.register_spatial_cache(f"attn_order{order_idx}", (fwd_indices, bwd_indices, cu_seqlens, max_len))
