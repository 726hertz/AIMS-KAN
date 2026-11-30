import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Autoformer_EncDec import series_decomp
from layers.Embed import DataEmbedding_wo_pos
from layers.StandardNorm import Normalize
from layers.ChebyKANLayer import ChebyKANLinear


class ChebyKANLayer(nn.Module):
    def __init__(self, in_features, out_features, order, alpha=0.25, beta=1.0):
        super().__init__()

        self.fc1 = ChebyKANLinear(in_features, out_features, order)

        num_basis = order + 1
        fan_in = in_features * num_basis

        std_r = (1.0 / fan_in) ** alpha
        std_b = (1.0 / fan_in) ** beta

        with torch.no_grad():
            for name, param in self.fc1.named_parameters():
                if 'base' in name or 'linear' in name:
                    nn.init.normal_(param, mean=0.0, std=std_r)
                elif 'weight' in name or 'coeff' in name or 'cheby' in name:
                    nn.init.normal_(param, mean=0.0, std=std_b)

    def forward(self, x):
        # x: [B, T, C]
        B, T, C = x.shape
        x_flat = x.reshape(B * T, C)
        x_bound = torch.tanh(x_flat)

        x = self.fc1(x_bound)
        x = x.reshape(B, T, -1).contiguous()
        return x


class LearnableFrequencyDisentangler(nn.Module):
    def __init__(
        self,
        seq_len,
        d_model,
        order,
        alpha_val=0.25,
        beta_val=1.0,
        dropout=0.1,
        init_scale=0.02
    ):
        super().__init__()

        self.seq_len = seq_len
        self.d_model = d_model
        self.freq_len = seq_len // 2 + 1

        k = torch.linspace(0, 1, self.freq_len).view(1, self.freq_len, 1)
        init_logits = 2.0 - 4.0 * k
        init_logits = init_logits.repeat(1, 1, d_model)

        self.mask_logits = nn.Parameter(init_logits)

        self.trend_norm = nn.LayerNorm(d_model)
        self.trend_mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model)
        )

        freq_order = max(1, order + 1)
        self.reim_kan = ChebyKANLayer(
            d_model,
            d_model,
            freq_order,
            alpha=alpha_val,
            beta=beta_val
        )

        self.season_norm = nn.LayerNorm(d_model)
        self.season_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model)
        )

        self._small_init(self.trend_mlp[-1])
        self._small_init(self.season_proj[-1])

        self.res_scale = nn.Parameter(torch.ones(1) * init_scale)

    def _small_init(self, layer):
        if isinstance(layer, nn.Linear):
            nn.init.normal_(layer.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(layer.bias)

    def _get_mask(self, freq_len, device, dtype):
        mask_logits = self.mask_logits

        if mask_logits.size(1) != freq_len:
            mask_logits = mask_logits.permute(0, 2, 1)
            mask_logits = F.interpolate(
                mask_logits,
                size=freq_len,
                mode='linear',
                align_corners=False
            )
            mask_logits = mask_logits.permute(0, 2, 1)

        return torch.sigmoid(mask_logits).to(device=device, dtype=dtype)

    def forward(self, x):
        # x: [B, T, D]
        B, T, D = x.shape

        x_fft = torch.fft.rfft(x, dim=1, norm='ortho')

        mask = self._get_mask(
            freq_len=x_fft.size(1),
            device=x_fft.device,
            dtype=x_fft.real.dtype
        )

        trend_fft = x_fft * mask
        season_fft = x_fft * (1.0 - mask)

        trend_time = torch.fft.irfft(
            trend_fft,
            n=T,
            dim=1,
            norm='ortho'
        )

        trend_res = self.trend_mlp(self.trend_norm(trend_time))

        season_real = self.reim_kan(season_fft.real)
        season_imag = self.reim_kan(season_fft.imag)

        season_delta_fft = torch.complex(season_real, season_imag)

        season_time = torch.fft.irfft(
            season_delta_fft,
            n=T,
            dim=1,
            norm='ortho'
        )

        season_res = self.season_proj(self.season_norm(season_time))

        out = x + torch.tanh(self.res_scale) * (trend_res + season_res)

        return out


class HighFreqDenoise(nn.Module):
    def __init__(self, d_model, init_threshold=0.005, init_strength=0.05):
        super().__init__()

        self.threshold = nn.Parameter(
            torch.ones(1, 1, d_model) * init_threshold
        )

        init_strength = max(min(init_strength, 0.99), 0.01)
        init_logit = math.log(init_strength / (1.0 - init_strength))

        self.strength_logit = nn.Parameter(
            torch.tensor(init_logit, dtype=torch.float32)
        )

    def forward(self, x):
        # x: [B, T, D]
        thr = torch.abs(self.threshold)

        x_denoised = torch.sign(x) * F.relu(torch.abs(x) - thr)

        strength = torch.sigmoid(self.strength_logit)

        out = x + strength * (x_denoised - x)

        return out


def frequency_interpolation(x, seq_len, target_len):
    # x: [B, D, seq_len]
    x = x.contiguous()

    len_ratio = seq_len / target_len

    x_fft = torch.fft.rfft(x, dim=2)

    out_fft = torch.zeros(
        [x_fft.size(0), x_fft.size(1), target_len // 2 + 1],
        dtype=x_fft.dtype,
        device=x_fft.device
    )

    copy_len = min(x_fft.size(2), out_fft.size(2))
    out_fft[:, :, :copy_len] = x_fft[:, :, :copy_len]

    out = torch.fft.irfft(out_fft, n=target_len, dim=2)
    out = out * len_ratio

    return out


class GatedTemporalConv(nn.Module):
    def __init__(self, d_model, kernel_size=5, dropout=0.1):
        super().__init__()

        padding = kernel_size // 2

        self.dwconv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model,
            kernel_size=kernel_size,
            padding=padding,
            groups=d_model
        )

        self.pwconv = nn.Conv1d(
            in_channels=d_model,
            out_channels=d_model * 2,
            kernel_size=1
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, T, D]
        x = x.transpose(1, 2)

        y = self.dwconv(x)
        y = self.pwconv(y)

        y_value, y_gate = y.chunk(2, dim=1)
        y = y_value * torch.sigmoid(y_gate)

        y = self.dropout(y)
        y = y.transpose(1, 2)

        return y


class M_KAN(nn.Module):
    def __init__(
        self,
        d_model,
        seq_len,
        order,
        alpha_val=0.25,
        beta_val=1.0,
        dropout=0.1
    ):
        super().__init__()

        self.channel_mixer = ChebyKANLayer(
            d_model,
            d_model,
            order,
            alpha=alpha_val,
            beta=beta_val
        )

        self.temporal_mixer = GatedTemporalConv(
            d_model=d_model,
            kernel_size=5,
            dropout=dropout
        )

        self.branch_gate = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x: [B, T, D]
        x_kan = self.channel_mixer(x)
        x_conv = self.temporal_mixer(x)

        gate = self.branch_gate(x.mean(dim=1)).unsqueeze(1)

        out = gate * x_kan + (1.0 - gate) * x_conv

        return out


class FusedFrequencyBlock(nn.Module):
    """
    融合后的频率模块。

    一次完成:
        1. 由低尺度频域插值重构高尺度低频部分
        2. 提取高尺度残差并做高频抑噪
        3. 使用 M-KAN 做尺度内混合
        4. 将低尺度表示以可学习强度回注到高尺度
    """

    def __init__(self, configs):
        super(FusedFrequencyBlock, self).__init__()

        self.configs = configs

        alpha_val = getattr(configs, 'kan_alpha', 0.25)
        beta_val = getattr(configs, 'kan_beta', 1.0)

        self.front_block = M_KAN(
            configs.d_model,
            configs.seq_len,
            order=configs.begin_order,
            alpha_val=alpha_val,
            beta_val=beta_val,
            dropout=configs.dropout
        )

        self.freq_scale = nn.Parameter(torch.ones(1) * 0.5)

        self.front_blocks = nn.ModuleList([
            M_KAN(
                configs.d_model,
                configs.seq_len,
                order=i + configs.begin_order + 1,
                alpha_val=alpha_val,
                beta_val=beta_val,
                dropout=configs.dropout
            )
            for i in range(configs.down_sampling_layers)
        ])

        self.high_denoise = HighFreqDenoise(
            d_model=configs.d_model,
            init_threshold=0.005,
            init_strength=0.05
        )

    def _level_lengths(self, i):
        seq_len = self.configs.seq_len // (
            self.configs.down_sampling_window ** (
                self.configs.down_sampling_layers - i
            )
        )
        target_len = self.configs.seq_len // (
            self.configs.down_sampling_window ** (
                self.configs.down_sampling_layers - i - 1
            )
        )
        return seq_len, target_len

    def forward(self, level_list):
        level_list_reverse = level_list.copy()
        level_list_reverse.reverse()

        if len(level_list_reverse) == 1:
            return [self.front_block(level_list_reverse[0])]

        # Step 1: multi-scale frequency residual decomposition.
        raw_low = level_list_reverse[0]
        decomposed_levels = [raw_low]

        for i in range(len(level_list_reverse) - 1):
            raw_high = level_list_reverse[i + 1]
            seq_len, target_len = self._level_lengths(i)

            low_recon = frequency_interpolation(
                raw_low.transpose(1, 2),
                seq_len,
                target_len
            ).transpose(1, 2)

            high_residual = raw_high - low_recon
            high_residual = self.high_denoise(high_residual)

            decomposed_levels.append(high_residual)
            raw_low = raw_high

        # Step 2: gated KAN/Conv mixing with learnable frequency reinjection.
        out_low = self.front_block(decomposed_levels[0])
        out_level_list = [out_low]

        for i in range(len(decomposed_levels) - 1):
            out_high = self.front_blocks[i](decomposed_levels[i + 1])
            seq_len, target_len = self._level_lengths(i)

            low_recon = frequency_interpolation(
                out_low.transpose(1, 2),
                seq_len,
                target_len
            ).transpose(1, 2)

            out_low = out_high + self.freq_scale * low_recon
            out_level_list.append(out_low)

        out_level_list.reverse()

        return out_level_list


class TemporalKANLayer(nn.Module):
    def __init__(self, seq_len, order, dropout=0.2):
        super().__init__()

        self.fc1 = ChebyKANLinear(seq_len, seq_len, order)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B_N, T, C = x.shape

        x = x.transpose(1, 2).contiguous()
        x = self.fc1(x.reshape(B_N * C, T))
        x = self.dropout(x)
        x = x.reshape(B_N, C, T).transpose(1, 2).contiguous()

        return x


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()

        self.configs = configs

        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.label_len = configs.label_len
        self.pred_len = configs.pred_len

        self.down_sampling_window = configs.down_sampling_window
        self.channel_independence = configs.channel_independence

        alpha_val = getattr(configs, 'kan_alpha', 0.25)
        beta_val = getattr(configs, 'kan_beta', 1.0)

        self.top_frequency_disentangler = LearnableFrequencyDisentangler(
            seq_len=configs.seq_len,
            d_model=configs.d_model,
            order=configs.begin_order,
            alpha_val=alpha_val,
            beta_val=beta_val,
            dropout=configs.dropout,
            init_scale=0.02
        )

        self.frequency_blocks = nn.ModuleList([
            FusedFrequencyBlock(configs) for _ in range(configs.e_layers)
        ])

        self.preprocess = series_decomp(configs.moving_avg)

        self.enc_in = configs.enc_in
        self.use_future_temporal_feature = configs.use_future_temporal_feature

        self.enc_embedding = DataEmbedding_wo_pos(
            1,
            configs.d_model,
            configs.embed,
            configs.freq,
            configs.dropout
        )

        self.layer = configs.e_layers

        self.normalize_layers = nn.ModuleList([
            Normalize(
                self.configs.enc_in,
                affine=True,
                non_norm=True if configs.use_norm == 0 else False
            )
            for _ in range(configs.down_sampling_layers + 1)
        ])

        self.projection_layer = nn.Linear(configs.d_model, 1, bias=True)

        self.predict_layer = nn.Linear(
            configs.seq_len,
            configs.pred_len
        )

    def forecast(self, x_enc):
        x_enc = self.__multi_level_process_inputs(x_enc)

        x_list = []

        for i, x in zip(range(len(x_enc)), x_enc):
            B, T, N = x.size()

            x = self.normalize_layers[i](x, 'norm')

            x = x.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

            x_list.append(x)

        enc_out_list = []

        for i, x in zip(range(len(x_list)), x_list):
            enc_out = self.enc_embedding(x, None)
            enc_out_list.append(enc_out)

        enc_out_list[0] = self.top_frequency_disentangler(enc_out_list[0])

        for i in range(self.layer):
            enc_out_list = self.frequency_blocks[i](enc_out_list)

        dec_out = enc_out_list[0]

        dec_out = self.predict_layer(
            dec_out.permute(0, 2, 1)
        ).permute(0, 2, 1)

        dec_out = self.projection_layer(dec_out).reshape(
            B,
            self.configs.c_out,
            self.pred_len
        ).permute(0, 2, 1).contiguous()

        dec_out = self.normalize_layers[0](dec_out, 'denorm')

        return dec_out

    def __multi_level_process_inputs(self, x_enc):
        down_pool = nn.AvgPool1d(self.configs.down_sampling_window)

        x_enc = x_enc.permute(0, 2, 1)

        x_enc_ori = x_enc

        x_enc_sampling_list = []
        x_enc_sampling_list.append(x_enc.permute(0, 2, 1))

        for i in range(self.configs.down_sampling_layers):
            x_enc_sampling = down_pool(x_enc_ori)

            x_enc_sampling_list.append(
                x_enc_sampling.permute(0, 2, 1)
            )

            x_enc_ori = x_enc_sampling

        return x_enc_sampling_list

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast':
            dec_out = self.forecast(x_enc)
            return dec_out
        else:
            raise ValueError('Other tasks not implemented yet')