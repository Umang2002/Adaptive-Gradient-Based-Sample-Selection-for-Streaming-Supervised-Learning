import os, json, time
import torch
import matplotlib.pyplot as plt

from src.eval.noise_filtering import recovery_at_top_k
from src.eval.speedup import elapsed


class EvalRunner:
    def __init__(self, test_loader, device, out_dir, eval_every=1000,
                 use_wandb=False, run_name='', config=None):
        self.test_loader = test_loader
        self.device      = device
        self.out_dir     = out_dir
        self.eval_every  = eval_every
        self.use_wandb   = use_wandb
        self.run_name    = run_name
        self.config      = config or {}
        self._t0         = time.time()

        self.scores         = []
        self.accepted       = []
        self.is_mislabelled = []
        self.eval_steps     = []
        self.eval_accs      = []

        os.makedirs(out_dir, exist_ok=True)

        if use_wandb:
            import wandb
            wandb.init(project='step-thesis', name=run_name, config=config)

    def log_step(self, step, score, accept, is_mis):
        self.scores.append(float(score))
        self.accepted.append(bool(accept))
        self.is_mislabelled.append(bool(is_mis))
        if self.use_wandb:
            import wandb
            wandb.log({'step': step, 'score': score, 'accepted': int(accept)}, step=step)

    def should_eval(self, step):
        return (step + 1) % self.eval_every == 0

    def eval_test(self, model, step):
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb in self.test_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                correct += (model(xb).argmax(1) == yb).sum().item()
                total   += len(yb)
        acc = correct / total
        self.eval_steps.append(step + 1)
        self.eval_accs.append(acc)
        model.train()
        print(f"  step {step+1:6d} | test acc {acc*100:.2f}%")
        if self.use_wandb:
            import wandb
            wandb.log({'test_acc': acc}, step=step)
        return acc

    def finalize(self, model):
        train_time   = elapsed(self._t0)
        total        = len(self.scores)
        n_accepted   = sum(self.accepted)
        final_acc    = self.eval_test(model, total - 1)
        noise_rec    = recovery_at_top_k(self.scores, self.is_mislabelled)

        metrics = {
            'experiment':                 self.run_name,
            'total_samples_streamed':     total,
            'samples_accepted':           n_accepted,
            'selection_rate':             round(n_accepted / total, 6),
            'final_test_acc':             round(final_acc, 6),
            'test_acc_curve':             list(zip(self.eval_steps, [round(a, 6) for a in self.eval_accs])),
            'train_time_sec':             round(train_time, 2),
            'noise_recovery_at_top_20pct': round(noise_rec, 4),
            'config':                     self.config,
        }

        with open(os.path.join(self.out_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=2)

        self._plot()

        if self.use_wandb:
            import wandb
            wandb.log({'final_test_acc': final_acc, 'noise_recovery': noise_rec})
            wandb.finish()

        return metrics

    def _plot(self):
        if not self.eval_steps:
            return
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(self.eval_steps, [a * 100 for a in self.eval_accs], marker='.', markersize=4)
        ax.set(xlabel='Samples seen', ylabel='Test Accuracy (%)', title=self.run_name)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, 'learning_curve.png'), dpi=150)
        plt.close()
