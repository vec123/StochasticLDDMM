"""Gradient and parameter inspection: norms, per-layer stats, requires_grad."""

import os
import torch

from src.resnet_lddmm.learning.callbacks.base import Callback


class NetworkStructureInspector(Callback):
    """Inspect and log the actual network structure once at the start."""

    def __init__(self):
        super().__init__(every_n_steps=0)  # Only run once

    def on_train_start(self, ctx):
        """Print and save detailed network structure."""
        stepper = ctx.stepper
        log_dir = os.path.join(ctx.log_dir, "grad_logs")
        os.makedirs(log_dir, exist_ok=True)

        output = []
        output.append("="*80)
        output.append("NETWORK STRUCTURE INSPECTION")
        output.append("="*80)

        # Flow parameters
        output.append("\n[FLOW PARAMETERS]")
        flow_total = 0
        for name, param in stepper.flow.named_parameters():
            size = param.numel()
            flow_total += size
            output.append(f"  {name}: {param.shape} = {size:,} params")
        output.append(f"  TOTAL FLOW: {flow_total:,} params\n")

        # Code source parameters
        output.append("[CODE SOURCE PARAMETERS]")
        code_total = 0
        for name, param in stepper.code_source.named_parameters():
            size = param.numel()
            code_total += size
            output.append(f"  {name}: {param.shape} = {size:,} params")
        output.append(f"  TOTAL CODE SOURCE: {code_total:,} params\n")

        # Encoder parameters (if exists)
        if hasattr(stepper.code_source, 'encoder'):
            output.append("[ENCODER PARAMETERS]")
            encoder_total = 0
            for name, param in stepper.code_source.encoder.named_parameters():
                size = param.numel()
                encoder_total += size
                output.append(f"  {name}: {param.shape} = {size:,} params")
            output.append(f"  TOTAL ENCODER: {encoder_total:,} params\n")

        output.append("="*80 + "\n")

        # Save to file
        output_text = "\n".join(output)
        save_path = os.path.join(log_dir, "network_structure.txt")
        with open(save_path, 'w') as f:
            f.write(output_text)


class GradientLogger(Callback):
    """Log detailed gradient information to grad_logs folder for analysis.

    Tracks gradient flow, parameter updates, and per-layer statistics.
    Saves to CSV files for post-training analysis.
    """

    def __init__(self, every_n_steps=50):
        super().__init__(every_n_steps)
        self.log_dir = None

    def on_train_start(self, ctx):
        """Create grad_logs directory at start of training."""
        self.log_dir = os.path.join(ctx.log_dir, "grad_logs")
        os.makedirs(self.log_dir, exist_ok=True)
        print(f"[GradientLogger] Logging to {self.log_dir}")

    def on_step_end(self, ctx, step, metrics, batch, pred):
        """Log gradient stats if due."""
        if not self._due(step) or self.log_dir is None:
            return

        stepper = ctx.stepper
        grad_info = self._compute_gradient_info(stepper)
        self._write_log(step, grad_info)

    def _compute_gradient_info(self, stepper):
        """Compute detailed gradient information."""
        info = {
            'flow': self._analyze_param_group(stepper.flow.parameters()),
            'code_source': self._analyze_param_group(stepper.code_source.parameters()),
        }

        # For EncoderCodes, encoder params are identical to code_source params, so skip duplication
        # Only log encoder separately if it has non-encoder params (like embeddings in AutoDecoderCodes)
        if hasattr(stepper.code_source, 'encoder'):
            encoder_params = list(stepper.code_source.encoder.parameters())
            code_source_params = list(stepper.code_source.parameters())

            # Only add encoder if it's not identical to code_source (i.e., has additional non-encoder params)
            if len(encoder_params) < len(code_source_params):
                info['encoder'] = self._analyze_param_group(stepper.code_source.encoder.parameters())

        return info

    @staticmethod
    def _analyze_param_group(parameters):
        """Analyze gradients for a parameter group."""
        params = list(parameters)

        grad_norms = []
        param_norms = []
        has_grad_count = 0
        zero_grad_count = 0
        nan_count = 0
        inf_count = 0
        total_param_count = 0
        num_tensors = len(params)

        for param in params:
            total_param_count += param.numel()
            param_norms.append(param.data.norm().item())

            if param.grad is None:
                continue

            has_grad_count += 1
            grad = param.grad.data
            grad_norm = grad.norm().item()
            grad_norms.append(grad_norm)

            if (grad == 0).all():
                zero_grad_count += 1
            if torch.isnan(grad).any():
                nan_count += 1
            if torch.isinf(grad).any():
                inf_count += 1

        total_param_norm = sum(p**2 for p in param_norms) ** 0.5
        total_grad_norm = sum(g**2 for g in grad_norms) ** 0.5

        update_ratio = total_grad_norm / total_param_norm if total_param_norm > 0 else 0

        return {
            'total_params': total_param_count,
            'num_tensors': num_tensors,
            'has_grad': has_grad_count,
            'zero_grad': zero_grad_count,
            'nan_count': nan_count,
            'inf_count': inf_count,
            'grad_norm': total_grad_norm,
            'param_norm': total_param_norm,
            'update_ratio': update_ratio,
            'avg_grad_norm': sum(grad_norms) / len(grad_norms) if grad_norms else 0,
        }

    def _write_log(self, step, grad_info):
        """Write gradient info to CSV file."""
        import csv

        csv_path = os.path.join(self.log_dir, "gradient_history.csv")

        # Check if file exists to write header
        file_exists = os.path.exists(csv_path)

        with open(csv_path, 'a', newline='') as f:
            fieldnames = ['step']

            # Add fields for each component
            for component in grad_info.keys():
                for key in grad_info[component].keys():
                    fieldnames.append(f'{component}_{key}')

            writer = csv.DictWriter(f, fieldnames=fieldnames)

            if not file_exists:
                writer.writeheader()

            # Build row
            row = {'step': step}
            for component, stats in grad_info.items():
                for key, value in stats.items():
                    row[f'{component}_{key}'] = value

            writer.writerow(row)

        # Also write a text summary for this step
        self._write_text_summary(step, grad_info)

    def _write_text_summary(self, step, grad_info):
        """Write human-readable summary for this step."""
        summary_path = os.path.join(self.log_dir, f"step_{step:06d}.txt")

        with open(summary_path, 'w') as f:
            f.write(f"Gradient Analysis - Step {step}\n")
            f.write("=" * 60 + "\n\n")

            for component, stats in grad_info.items():
                f.write(f"[{component.upper()}]\n")
                f.write(f"  Total parameters: {stats['total_params']:,}\n")
                f.write(f"  Parameter tensors: {stats['num_tensors']}\n")
                f.write(f"  Tensors with gradients: {stats['has_grad']}/{stats['num_tensors']}\n")
                f.write(f"  Tensors with zero gradients: {stats['zero_grad']}\n")
                f.write(f"  NaN detected: {stats['nan_count']}\n")
                f.write(f"  Inf detected: {stats['inf_count']}\n")
                f.write(f"  Gradient norm: {stats['grad_norm']:.4e}\n")
                f.write(f"  Parameter norm: {stats['param_norm']:.4e}\n")
                f.write(f"  Update ratio (grad/param): {stats['update_ratio']:.4e}\n")
                f.write(f"  Avg gradient: {stats['avg_grad_norm']:.4e}\n")
                f.write("\n")


class RequiresGradMonitor(Callback):
    """Monitor requires_grad status of encoder pose tensors.

    Ensures rotation matrix has requires_grad=True so gradients flow back to encoder.
    Saves a detailed report of all tensor requires_grad status to log directory.
    """

    def __init__(self, every_n_steps=100):
        super().__init__(every_n_steps)
        self.log_dir = None

    def on_train_start(self, ctx):
        """Create log directory."""
        self.log_dir = os.path.join(ctx.log_dir, "requires_grad_logs")
        os.makedirs(self.log_dir, exist_ok=True)

    def on_step_end(self, ctx, step, metrics, batch, pred):
        """Check and log requires_grad status if due."""
        if not self._due(step):
            return

        stepper = ctx.stepper
        code_source = stepper.code_source if hasattr(stepper, 'code_source') else None
        flow = stepper.flow if hasattr(stepper, 'flow') else None

        report = {}

        # Check encoder pose requires_grad
        if code_source is not None and hasattr(code_source, 'get_pose'):
            rotation, translation = code_source.get_pose()
            report['encoder_pose'] = {
                'rotation_requires_grad': rotation.requires_grad if rotation is not None else 'N/A',
                'rotation_grad_fn': str(rotation.grad_fn) if rotation is not None else 'N/A',
                'translation_requires_grad': translation.requires_grad if translation is not None else 'N/A',
            }

            # ERROR: rotation must require grad!
            if rotation is not None and not rotation.requires_grad:
                print(f"[REQUIRES_GRAD_ERROR] Step {step}: rotation.requires_grad=False!")
                print(f"  This breaks gradient flow to encoder!")
                report['encoder_pose']['ERROR'] = 'rotation.requires_grad=False'

        # Check all encoder parameters
        if code_source is not None and hasattr(code_source, 'encoder'):
            encoder_requires_grad = []
            for name, param in code_source.encoder.named_parameters():
                encoder_requires_grad.append({
                    'name': name,
                    'requires_grad': param.requires_grad,
                    'shape': str(param.shape),
                })
            report['encoder_params'] = encoder_requires_grad

        # Check flow parameters
        if flow is not None:
            flow_requires_grad = []
            for name, param in flow.named_parameters():
                flow_requires_grad.append({
                    'name': name,
                    'requires_grad': param.requires_grad,
                    'shape': str(param.shape),
                })
            report['flow_params'] = flow_requires_grad

        # Save report
        self._save_report(step, report)

    def _save_report(self, step, report):
        """Save requires_grad status report to file."""
        report_path = os.path.join(self.log_dir, f"step_{step:06d}.txt")

        with open(report_path, 'w') as f:
            f.write(f"Requires Grad Status - Step {step}\n")
            f.write("=" * 80 + "\n\n")

            # Encoder pose
            if 'encoder_pose' in report:
                f.write("[ENCODER POSE]\n")
                pose_info = report['encoder_pose']
                for key, value in pose_info.items():
                    f.write(f"  {key}: {value}\n")
                f.write("\n")

            # Encoder parameters
            if 'encoder_params' in report:
                f.write("[ENCODER PARAMETERS]\n")
                encoder_params = report['encoder_params']
                requires_grad_count = sum(1 for p in encoder_params if p['requires_grad'])
                f.write(f"  Total: {len(encoder_params)}, with requires_grad: {requires_grad_count}\n\n")
                for p in encoder_params:
                    f.write(f"  {p['name']:<50} requires_grad={p['requires_grad']:<5} shape={p['shape']}\n")
                f.write("\n")

            # Flow parameters
            if 'flow_params' in report:
                f.write("[FLOW PARAMETERS]\n")
                flow_params = report['flow_params']
                requires_grad_count = sum(1 for p in flow_params if p['requires_grad'])
                f.write(f"  Total: {len(flow_params)}, with requires_grad: {requires_grad_count}\n\n")
                for p in flow_params:
                    f.write(f"  {p['name']:<50} requires_grad={p['requires_grad']:<5} shape={p['shape']}\n")
                f.write("\n")
