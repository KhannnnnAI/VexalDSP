"""SAMPLING ONLY."""

import torch
import numpy as np
from tqdm import tqdm

from audiosr.latent_diffusion.modules.diffusionmodules.util import (
    make_ddim_sampling_parameters,
    make_ddim_timesteps,
    noise_like,
    extract_into_tensor,
)


class DDIMSampler(object):
    def __init__(self, model, schedule="linear", device=torch.device("cuda"), **kwargs):
        super().__init__()
        self.model = model
        self.ddpm_num_timesteps = model.num_timesteps
        self.schedule = schedule
        self.device = device

    def register_buffer(self, name, attr):
        if type(attr) == torch.Tensor:
            if attr.device != self.device:
                is_mps = self.device == "mps" or self.device == torch.device("mps")
                if is_mps and attr.dtype == torch.float64:
                    attr = attr.to(self.device, dtype=torch.float32)
                else:
                    attr = attr.to(self.device)
        setattr(self, name, attr)

    def make_schedule(
        self, ddim_num_steps, ddim_discretize="uniform", ddim_eta=0.0, verbose=True
    ):
        self.ddim_timesteps = make_ddim_timesteps(
            ddim_discr_method=ddim_discretize,
            num_ddim_timesteps=ddim_num_steps,
            num_ddpm_timesteps=self.ddpm_num_timesteps,
            verbose=verbose,
        )
        alphas_cumprod = self.model.alphas_cumprod
        assert (
            alphas_cumprod.shape[0] == self.ddpm_num_timesteps
        ), "alphas have to be defined for each timestep"
        to_torch = lambda x: x.clone().detach().to(torch.float32).to(self.model.device)

        self.register_buffer("betas", to_torch(self.model.betas))
        self.register_buffer("alphas_cumprod", to_torch(alphas_cumprod))
        self.register_buffer(
            "alphas_cumprod_prev", to_torch(self.model.alphas_cumprod_prev)
        )

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.register_buffer(
            "sqrt_alphas_cumprod", to_torch(np.sqrt(alphas_cumprod.cpu()))
        )
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            to_torch(np.sqrt(1.0 - alphas_cumprod.cpu())),
        )
        self.register_buffer(
            "log_one_minus_alphas_cumprod", to_torch(np.log(1.0 - alphas_cumprod.cpu()))
        )
        self.register_buffer(
            "sqrt_recip_alphas_cumprod", to_torch(np.sqrt(1.0 / alphas_cumprod.cpu()))
        )
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod",
            to_torch(np.sqrt(1.0 / alphas_cumprod.cpu() - 1)),
        )

        # ddim sampling parameters
        ddim_sigmas, ddim_alphas, ddim_alphas_prev = make_ddim_sampling_parameters(
            alphacums=alphas_cumprod.cpu(),
            ddim_timesteps=self.ddim_timesteps,
            eta=ddim_eta,
            verbose=verbose,
        )
        self.register_buffer("ddim_sigmas", ddim_sigmas)
        self.register_buffer("ddim_alphas", ddim_alphas)
        self.register_buffer("ddim_alphas_prev", ddim_alphas_prev)
        self.register_buffer("ddim_sqrt_one_minus_alphas", np.sqrt(1.0 - ddim_alphas))
        sigmas_for_original_sampling_steps = ddim_eta * torch.sqrt(
            (1 - self.alphas_cumprod_prev)
            / (1 - self.alphas_cumprod)
            * (1 - self.alphas_cumprod / self.alphas_cumprod_prev)
        )
        self.register_buffer(
            "ddim_sigmas_for_original_num_steps", sigmas_for_original_sampling_steps
        )

    @torch.no_grad()
    def sample(
        self,
        S,
        batch_size,
        shape,
        conditioning=None,
        callback=None,
        normals_sequence=None,
        img_callback=None,
        quantize_x0=False,
        eta=0.0,
        mask=None,
        x0=None,
        temperature=1.0,
        noise_dropout=0.0,
        score_corrector=None,
        corrector_kwargs=None,
        verbose=True,
        x_T=None,
        log_every_t=100,
        unconditional_guidance_scale=1.0,
        unconditional_conditioning=None,  # this has to come in the same format as the conditioning, # e.g. as encoded tokens, ...
        dynamic_threshold=None,
        ucg_schedule=None,
        return_intermediates=True,
        sampler_type="ddim",
        chunk_seeds=None,
        **kwargs,
    ):
        self.make_schedule(ddim_num_steps=S, ddim_eta=eta, verbose=verbose)
        # sampling
        C, H, W = shape
        size = (batch_size, C, H, W)
        # print(f'Data shape for DDIM sampling is {size}, eta {eta}')

        samples, intermediates = self.ddim_sampling(
            conditioning,
            size,
            callback=callback,
            img_callback=img_callback,
            quantize_denoised=quantize_x0,
            mask=mask,
            x0=x0,
            ddim_use_original_steps=False,
            noise_dropout=noise_dropout,
            temperature=temperature,
            score_corrector=score_corrector,
            corrector_kwargs=corrector_kwargs,
            x_T=x_T,
            log_every_t=log_every_t,
            unconditional_guidance_scale=unconditional_guidance_scale,
            unconditional_conditioning=unconditional_conditioning,
            dynamic_threshold=dynamic_threshold,
            ucg_schedule=ucg_schedule,
            return_intermediates=return_intermediates,
            sampler_type=sampler_type,
            chunk_seeds=chunk_seeds,
        )
        return samples, intermediates

    @staticmethod
    def _build_batched_cfg_cond(cond, uncond):
        """Concatenate conditional and unconditional dicts once so CFG runs in 1 batched UNet forward."""
        if not (isinstance(cond, dict) and isinstance(uncond, dict)):
            return None
        c_in = {}
        for k, v_c in cond.items():
            if k not in uncond:
                return None
            v_u = uncond[k]
            if isinstance(v_c, torch.Tensor) and isinstance(v_u, torch.Tensor):
                c_in[k] = torch.cat([v_c, v_u], dim=0)
            elif isinstance(v_c, list) and isinstance(v_u, list) and len(v_c) == len(v_u):
                if all(isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) for a, b in zip(v_c, v_u)):
                    c_in[k] = [torch.cat([a, b], dim=0) for a, b in zip(v_c, v_u)]
                else:
                    return None
            else:
                return None
        return c_in

    @torch.no_grad()
    def ddim_sampling(
        self,
        cond,
        shape,
        x_T=None,
        ddim_use_original_steps=False,
        callback=None,
        timesteps=None,
        quantize_denoised=False,
        mask=None,
        x0=None,
        img_callback=None,
        log_every_t=100,
        temperature=1.0,
        noise_dropout=0.0,
        score_corrector=None,
        corrector_kwargs=None,
        unconditional_guidance_scale=1.0,
        unconditional_conditioning=None,
        dynamic_threshold=None,
        ucg_schedule=None,
        return_intermediates=True,
        sampler_type="ddim",
        chunk_seeds=None,
    ):
        device = self.model.betas.device
        b = shape[0]
        if x_T is None:
            if chunk_seeds is not None and len(chunk_seeds) == b:
                img = self._seeded_batch_noise(shape, chunk_seeds, step_offset=0, device=device)
            else:
                img = torch.randn(shape, device=device)
        else:
            img = x_T.to(device=device)

        if timesteps is None:
            timesteps = (
                self.ddpm_num_timesteps
                if ddim_use_original_steps
                else self.ddim_timesteps
            )
        elif timesteps is not None and not ddim_use_original_steps:
            subset_end = (
                int(
                    min(timesteps / self.ddim_timesteps.shape[0], 1)
                    * self.ddim_timesteps.shape[0]
                )
                - 1
            )
            timesteps = self.ddim_timesteps[:subset_end]

        intermediates = {"x_inter": [img], "pred_x0": [img]} if return_intermediates else None
        time_range = (
            reversed(range(0, timesteps))
            if ddim_use_original_steps
            else np.flip(timesteps)
        )
        total_steps = timesteps if ddim_use_original_steps else timesteps.shape[0]
        use_dpmpp = str(sampler_type or "ddim").lower() in ("dpmpp", "dpmpp_2m", "dpm++")
        sampler_label = "DPM-Solver++ 2M" if use_dpmpp else "DDIM"
        print(f"Running {sampler_label} Sampling with {total_steps} timesteps (batch={b})")

        # Precompute batched CFG conditioning once for the whole sampling loop
        batched_cfg_cond = None
        if unconditional_conditioning is not None and (
            unconditional_guidance_scale != 1.0 or ucg_schedule is not None
        ):
            batched_cfg_cond = self._build_batched_cfg_cond(cond, unconditional_conditioning)

        iterator = tqdm(time_range, desc=f"{sampler_label} Sampler", total=total_steps)
        prev_x0 = None
        prev_lambda = None

        for i, step in enumerate(iterator):
            index = total_steps - i - 1
            ts = torch.full((b,), step, device=device, dtype=torch.long)

            if mask is not None:
                assert x0 is not None
                img_orig = self.model.q_sample(
                    x0, ts
                )  # TODO: deterministic forward pass?
                img = img_orig * mask + (1.0 - mask) * img

            if ucg_schedule is not None:
                assert len(ucg_schedule) == len(time_range)
                unconditional_guidance_scale = ucg_schedule[i]

            if use_dpmpp:
                img, pred_x0, prev_lambda = self.p_sample_dpmpp_2m(
                    img,
                    cond,
                    ts,
                    index=index,
                    use_original_steps=ddim_use_original_steps,
                    unconditional_guidance_scale=unconditional_guidance_scale,
                    unconditional_conditioning=unconditional_conditioning,
                    batched_cfg_cond=batched_cfg_cond,
                    prev_x0=prev_x0,
                    prev_lambda=prev_lambda,
                    is_last=(i == total_steps - 1),
                )
                prev_x0 = pred_x0
            else:
                outs = self.p_sample_ddim(
                    img,
                    cond,
                    ts,
                    index=index,
                    use_original_steps=ddim_use_original_steps,
                    quantize_denoised=quantize_denoised,
                    temperature=temperature,
                    noise_dropout=noise_dropout,
                    score_corrector=score_corrector,
                    corrector_kwargs=corrector_kwargs,
                    unconditional_guidance_scale=unconditional_guidance_scale,
                    unconditional_conditioning=unconditional_conditioning,
                    dynamic_threshold=dynamic_threshold,
                    batched_cfg_cond=batched_cfg_cond,
                    chunk_seeds=chunk_seeds,
                    step_idx=i,
                )
                img, pred_x0 = outs

            if callback:
                callback(i)
            if img_callback:
                img_callback(pred_x0, i)

            if return_intermediates and (index % log_every_t == 0 or index == total_steps - 1):
                intermediates["x_inter"].append(img)
                intermediates["pred_x0"].append(pred_x0)
            if not use_dpmpp:
                del pred_x0

        if batched_cfg_cond is not None:
            del batched_cfg_cond
        if prev_x0 is not None:
            del prev_x0

        return img, intermediates

    def _apply_cfg_model(self, x, c, t, unconditional_guidance_scale, unconditional_conditioning, batched_cfg_cond=None):
        if unconditional_conditioning is None or unconditional_guidance_scale == 1.0:
            return self.model.apply_model(x, t, c)

        if batched_cfg_cond is not None:
            x_in = torch.cat([x, x], dim=0)
            t_in = torch.cat([t, t], dim=0)
            out_both = self.model.apply_model(x_in, t_in, batched_cfg_cond)
            model_t, model_uncond = out_both.chunk(2, dim=0)
            del x_in, t_in, out_both
        else:
            assert isinstance(c, dict)
            assert isinstance(unconditional_conditioning, dict)
            model_t = self.model.apply_model(x, t, c)
            model_uncond = self.model.apply_model(x, t, unconditional_conditioning)

        model_output = model_uncond + unconditional_guidance_scale * (
            model_t - model_uncond
        )
        del model_t, model_uncond
        return model_output

    @torch.no_grad()
    def p_sample_dpmpp_2m(
        self,
        x,
        c,
        t,
        index,
        use_original_steps=False,
        unconditional_guidance_scale=1.0,
        unconditional_conditioning=None,
        batched_cfg_cond=None,
        prev_x0=None,
        prev_lambda=None,
        is_last=False,
    ):
        b, *_, device = *x.shape, x.device
        model_output = self._apply_cfg_model(
            x, c, t, unconditional_guidance_scale, unconditional_conditioning, batched_cfg_cond
        )

        alphas = self.model.alphas_cumprod if use_original_steps else self.ddim_alphas
        alphas_prev = (
            self.model.alphas_cumprod_prev
            if use_original_steps
            else self.ddim_alphas_prev
        )
        a_t = torch.as_tensor(alphas[index], device=device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
        a_prev = torch.as_tensor(alphas_prev[index], device=device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
        sigma_t = (1.0 - a_t).sqrt()
        alpha_t = a_t.sqrt()
        sigma_prev = (1.0 - a_prev).sqrt()
        alpha_prev = a_prev.sqrt()

        if self.model.parameterization == "v":
            pred_x0 = self.model.predict_start_from_z_and_v(x, t, model_output)
        else:
            pred_x0 = (x - sigma_t * model_output) / alpha_t

        if is_last:
            return pred_x0, pred_x0, None

        lam_t = torch.log(alpha_t / sigma_t)
        lam_prev = torch.log(alpha_prev / sigma_prev)
        h = lam_prev - lam_t

        if prev_x0 is None or prev_lambda is None:
            x_prev = (sigma_prev / sigma_t) * x - (alpha_prev * torch.expm1(-h)) * pred_x0
        else:
            h_last = lam_t - prev_lambda
            r = h_last / h
            d_i = (1.0 + 1.0 / (2.0 * r)) * pred_x0 - (1.0 / (2.0 * r)) * prev_x0
            x_prev = (sigma_prev / sigma_t) * x - (alpha_prev * torch.expm1(-h)) * d_i

        return x_prev, pred_x0, lam_t

    @staticmethod
    def _seeded_batch_noise(shape, chunk_seeds, step_offset: int, device):
        """
        Generate deterministic per-item Gaussian noise matching Intel iGPU's NumPy PCG64 RNG
        so paired Stereo Left & Right chunks share the exact same diffusion trajectory across RTX & iGPU.
        """
        item_shape = shape[1:]
        cache = {}
        parts = []
        for s_val in chunk_seeds:
            key = (int(s_val) + int(step_offset) * 10007) & 0xFFFFFFFF
            if key not in cache:
                rng = np.random.default_rng(key)
                cache[key] = rng.standard_normal(item_shape, dtype=np.float32)
            parts.append(cache[key])
        arr = np.stack(parts, axis=0)
        return torch.from_numpy(arr).to(device=device)

    @torch.no_grad()
    def p_sample_ddim(
        self,
        x,
        c,
        t,
        index,
        repeat_noise=False,
        use_original_steps=False,
        quantize_denoised=False,
        temperature=1.0,
        noise_dropout=0.0,
        score_corrector=None,
        corrector_kwargs=None,
        unconditional_guidance_scale=1.0,
        unconditional_conditioning=None,
        dynamic_threshold=None,
        batched_cfg_cond=None,
        chunk_seeds=None,
        step_idx=0,
    ):
        b, *_, device = *x.shape, x.device

        model_output = self._apply_cfg_model(
            x, c, t, unconditional_guidance_scale, unconditional_conditioning, batched_cfg_cond
        )

        if self.model.parameterization == "v":
            e_t = self.model.predict_eps_from_z_and_v(x, t, model_output)
        else:
            e_t = model_output

        if score_corrector is not None:
            assert self.model.parameterization == "eps", "not implemented"
            e_t = score_corrector.modify_score(
                self.model, e_t, x, t, c, **corrector_kwargs
            )

        alphas = self.model.alphas_cumprod if use_original_steps else self.ddim_alphas
        alphas_prev = (
            self.model.alphas_cumprod_prev
            if use_original_steps
            else self.ddim_alphas_prev
        )
        sqrt_one_minus_alphas = (
            self.model.sqrt_one_minus_alphas_cumprod
            if use_original_steps
            else self.ddim_sqrt_one_minus_alphas
        )
        sigmas = (
            self.model.ddim_sigmas_for_original_num_steps
            if use_original_steps
            else self.ddim_sigmas
        )
        # select parameters corresponding to the currently considered timestep
        a_t = torch.full((b, 1, 1, 1), alphas[index], device=device)
        a_prev = torch.full((b, 1, 1, 1), alphas_prev[index], device=device)
        sigma_t = torch.full((b, 1, 1, 1), sigmas[index], device=device)
        sqrt_one_minus_at = torch.full(
            (b, 1, 1, 1), sqrt_one_minus_alphas[index], device=device
        )

        # current prediction for x_0
        if self.model.parameterization != "v":
            pred_x0 = (x - sqrt_one_minus_at * e_t) / a_t.sqrt()
        else:
            pred_x0 = self.model.predict_start_from_z_and_v(x, t, model_output)

        if quantize_denoised:
            pred_x0, _, *_ = self.model.first_stage_model.quantize(pred_x0)

        if dynamic_threshold is not None:
            raise NotImplementedError()

        # direction pointing to x_t
        dir_xt = (1.0 - a_prev - sigma_t**2).sqrt() * e_t
        if chunk_seeds is not None and len(chunk_seeds) == b:
            raw_noise = self._seeded_batch_noise(x.shape, chunk_seeds, step_offset=step_idx + 1, device=device)
        else:
            raw_noise = noise_like(x.shape, device, repeat_noise)
        noise = sigma_t * raw_noise * temperature
        if noise_dropout > 0.0:
            noise = torch.nn.functional.dropout(noise, p=noise_dropout)
        x_prev = a_prev.sqrt() * pred_x0 + dir_xt + noise
        return x_prev, pred_x0

    @torch.no_grad()
    def encode(
        self,
        x0,
        c,
        t_enc,
        use_original_steps=False,
        return_intermediates=None,
        unconditional_guidance_scale=1.0,
        unconditional_conditioning=None,
        callback=None,
    ):
        num_reference_steps = (
            self.ddpm_num_timesteps
            if use_original_steps
            else self.ddim_timesteps.shape[0]
        )

        assert t_enc <= num_reference_steps
        num_steps = t_enc

        if use_original_steps:
            alphas_next = self.alphas_cumprod[:num_steps]
            alphas = self.alphas_cumprod_prev[:num_steps]
        else:
            alphas_next = self.ddim_alphas[:num_steps]
            alphas = torch.tensor(self.ddim_alphas_prev[:num_steps])

        x_next = x0
        intermediates = []
        inter_steps = []
        for i in tqdm(range(num_steps), desc="Encoding Image"):
            t = torch.full(
                (x0.shape[0],), i, device=self.model.device, dtype=torch.long
            )
            if unconditional_guidance_scale == 1.0:
                noise_pred = self.model.apply_model(x_next, t, c)
            else:
                assert unconditional_conditioning is not None
                e_t_uncond, noise_pred = torch.chunk(
                    self.model.apply_model(
                        torch.cat((x_next, x_next)),
                        torch.cat((t, t)),
                        torch.cat((unconditional_conditioning, c)),
                    ),
                    2,
                )
                noise_pred = e_t_uncond + unconditional_guidance_scale * (
                    noise_pred - e_t_uncond
                )

            xt_weighted = (alphas_next[i] / alphas[i]).sqrt() * x_next
            weighted_noise_pred = (
                alphas_next[i].sqrt()
                * ((1 / alphas_next[i] - 1).sqrt() - (1 / alphas[i] - 1).sqrt())
                * noise_pred
            )
            x_next = xt_weighted + weighted_noise_pred
            if (
                return_intermediates
                and i % (num_steps // return_intermediates) == 0
                and i < num_steps - 1
            ):
                intermediates.append(x_next)
                inter_steps.append(i)
            elif return_intermediates and i >= num_steps - 2:
                intermediates.append(x_next)
                inter_steps.append(i)
            if callback:
                callback(i)

        out = {"x_encoded": x_next, "intermediate_steps": inter_steps}
        if return_intermediates:
            out.update({"intermediates": intermediates})
        return x_next, out

    @torch.no_grad()
    def stochastic_encode(self, x0, t, use_original_steps=False, noise=None):
        # fast, but does not allow for exact reconstruction
        # t serves as an index to gather the correct alphas
        if use_original_steps:
            sqrt_alphas_cumprod = self.sqrt_alphas_cumprod
            sqrt_one_minus_alphas_cumprod = self.sqrt_one_minus_alphas_cumprod
        else:
            sqrt_alphas_cumprod = torch.sqrt(self.ddim_alphas)
            sqrt_one_minus_alphas_cumprod = self.ddim_sqrt_one_minus_alphas

        if noise is None:
            noise = torch.randn_like(x0)
        return (
            extract_into_tensor(sqrt_alphas_cumprod, t, x0.shape) * x0
            + extract_into_tensor(sqrt_one_minus_alphas_cumprod, t, x0.shape) * noise
        )

    @torch.no_grad()
    def decode(
        self,
        x_latent,
        cond,
        t_start,
        unconditional_guidance_scale=1.0,
        unconditional_conditioning=None,
        use_original_steps=False,
        callback=None,
    ):
        timesteps = (
            np.arange(self.ddpm_num_timesteps)
            if use_original_steps
            else self.ddim_timesteps
        )
        timesteps = timesteps[:t_start]

        time_range = np.flip(timesteps)
        total_steps = timesteps.shape[0]
        print(f"Running DDIM Sampling with {total_steps} timesteps")

        iterator = tqdm(time_range, desc="Decoding image", total=total_steps)
        x_dec = x_latent
        for i, step in enumerate(iterator):
            index = total_steps - i - 1
            ts = torch.full(
                (x_latent.shape[0],), step, device=x_latent.device, dtype=torch.long
            )
            x_dec, _ = self.p_sample_ddim(
                x_dec,
                cond,
                ts,
                index=index,
                use_original_steps=use_original_steps,
                unconditional_guidance_scale=unconditional_guidance_scale,
                unconditional_conditioning=unconditional_conditioning,
            )
            if callback:
                callback(i)
        return x_dec
