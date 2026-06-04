"""
ShadowReplay — Self-Calibrating Weight Adjustment via PyTorch Autograd.

This module implements the learning loop for the ServerDigitalTwin.
It replays historical telemetry through the causal graph, compares the
Twin's predictions against actual outcomes, and uses PyTorch's Autograd
engine to compute exact gradients and adjust edge weights via the Adam
optimizer.

Architecture:
  1. SEED WEIGHTS:   Industry-average weights from research (cold start)
  2. FORWARD PASS:   Telemetry → stress scores → propagate through graph (differentiable)
  3. LOSS:           MSE between predicted crash probability and actual outcome
  4. BACKPROPAGATION: loss.backward() — PyTorch Autograd computes all gradients automatically
  5. OPTIMIZER STEP:  Adam optimizer updates all edge weights
  6. CLAMP:          Weights clamped to [floor, ceiling] after each step
  7. REPEAT:         Loop over historical data until weights converge

Key advantage over the pure-Python implementation:
  - PyTorch's Autograd handles the exact derivative chain through feedback loops
    via Backpropagation Through Time (BPTT) — no manual gradient routing needed.
  - The Adam optimizer adapts per-weight learning rates, preventing oscillation
    on volatile edges and giving larger nudges to stale edges.
  - torch.max(observed, propagated) automatically zeros gradient through edges
    that didn't determine a node's stress (observation-dominated case).
"""

import torch
import copy


class ShadowReplay:
    """
    Self-calibrating learning loop for the ServerDigitalTwin.

    Given historical telemetry with labeled crash/no-crash outcomes,
    this class adjusts the Twin's edge weights via PyTorch's Adam optimizer
    so that the graph's predictions match the server's real behavior.
    """

    def __init__(self, twin, learning_rate=0.005, weight_floor=0.05, weight_ceiling=0.99):
        """
        Args:
            twin: A ServerDigitalTwin instance (nn.Module with learnable edge weights).
            learning_rate: Step size for weight updates (used by Adam optimizer).
            weight_floor: Minimum allowed weight (prevents edges from dying).
            weight_ceiling: Maximum allowed weight (prevents runaway amplification).
        """
        self.twin = twin
        self.learning_rate = learning_rate
        self.weight_floor = weight_floor
        self.weight_ceiling = weight_ceiling

        # Adam optimizer — adapts per-weight learning rates automatically
        self.optimizer = torch.optim.Adam(twin.parameters(), lr=learning_rate)

        # Store seed weights for drift tracking
        self.seed_forward = twin.seed_forward_weights.clone().detach()
        self.seed_feedback = twin.seed_feedback_weights.clone().detach()

        # Training history
        self.training_history = []

    # =================================================================
    # FORWARD PASS (wraps the Twin's differentiable forward())
    # =================================================================
    def _forward_pass(self, telemetry: dict) -> dict:
        """
        Run a single forward pass through the causal graph.

        This wraps the Twin's PyTorch forward() method and returns results
        in the same dict format as the old pure-Python implementation for
        backward compatibility with tests.

        Returns:
            A dict with:
              - "stress": {node_name: float} — stress values for all nodes
              - "source": {node_name: "observed" | "propagated" | "none"}
        """
        observed = self.twin._telemetry_to_observed(telemetry)

        # Run the differentiable forward pass
        stress_tensor = self.twin(observed)

        # Build backward-compatible result dicts
        stress_dict = {}
        source_dict = {}

        for i, name in enumerate(self.twin.node_names):
            stress_val = stress_tensor[i].item()
            obs_val = observed[i].item()
            stress_dict[name] = stress_val

            # Determine source type for compatibility
            if obs_val > 0 and abs(obs_val - stress_val) < 1e-6:
                source_dict[name] = "observed"
            elif stress_val > 1e-10:
                source_dict[name] = "propagated"
            else:
                source_dict[name] = "none"

        return {
            "stress": stress_dict,
            "source": source_dict,
        }

    # =================================================================
    # LOSS FUNCTION
    # =================================================================
    @staticmethod
    def _compute_loss(predicted_crash_stress: torch.Tensor,
                      actual_crashed: bool) -> tuple:
        """
        Compute the prediction error (loss).

        Loss = Mean Squared Error between predicted crash probability
        and the actual binary outcome (1.0 = crashed, 0.0 = survived).

        Args:
            predicted_crash_stress: Tensor scalar — stress at the Crash node.
            actual_crashed: Whether the server actually crashed at this timestep.

        Returns:
            (loss_tensor, target_value)
        """
        target = torch.tensor(1.0 if actual_crashed else 0.0)
        loss = 0.5 * (predicted_crash_stress - target) ** 2  # L = ½(ŷ - y)²
        return loss, target.item()

    # =================================================================
    # THE FULL SHADOW REPLAY TRAINING LOOP
    # =================================================================
    def train(self, training_data: list, epochs: int = 10, verbose: bool = True) -> dict:
        """
        Run the full Shadow Replay learning loop using PyTorch Autograd.

        For each training sample:
          1. Forward pass through the causal graph (differentiable)
          2. Compute MSE loss against the actual crash outcome
          3. loss.backward() — PyTorch computes all gradients automatically
          4. optimizer.step() — Adam updates all edge weights
          5. Clamp weights to [floor, ceiling]

        Args:
            training_data: A list of labeled training samples. Each sample is:
                {
                    "telemetry": {metric_key: raw_value, ...},
                    "crashed": bool  # True if server crashed at this timestep
                }

            epochs: Number of complete passes through the training data.
            verbose: Whether to print progress.

        Returns:
            {
                "final_weights": {(source, target): weight},
                "weight_drift": {(source, target): {"seed": w0, "final": wf, "drift": delta}},
                "loss_history": [avg_loss_per_epoch],
                "total_samples": int,
                "convergence_achieved": bool
            }
        """
        crash_idx = self.twin.node_to_idx["Server Crash / Node Evacuation"]
        num_params = sum(p.numel() for p in self.twin.parameters())

        if verbose:
            print(f"  Shadow Replay (PyTorch Autograd): {len(training_data)} samples, {epochs} epochs")
            print(f"  Optimizer: Adam (lr={self.learning_rate})")
            print(f"  Weight bounds: [{self.weight_floor}, {self.weight_ceiling}]")
            print(f"  Trainable parameters: {num_params}")
            print()

        loss_history = []

        for epoch in range(epochs):
            epoch_losses = []
            epoch_weight_changes = 0

            for sample in training_data:
                telemetry = sample["telemetry"]
                actual_crashed = sample["crashed"]

                # Snapshot weights before step (for change counting)
                old_fw = self.twin.forward_weights.data.clone()
                old_fb = self.twin.feedback_weights.data.clone()

                # --- ZERO GRADIENTS ---
                self.optimizer.zero_grad()

                # --- FORWARD PASS (differentiable) ---
                observed = self.twin._telemetry_to_observed(telemetry)
                stress = self.twin(observed)
                crash_stress = stress[crash_idx]

                # --- LOSS ---
                loss, _ = self._compute_loss(crash_stress, actual_crashed)
                epoch_losses.append(loss.item())

                # --- BACKWARD PASS (PyTorch Autograd) ---
                loss.backward()

                # --- OPTIMIZER STEP (Adam) ---
                self.optimizer.step()

                # --- CLAMP WEIGHTS ---
                with torch.no_grad():
                    self.twin.forward_weights.clamp_(self.weight_floor, self.weight_ceiling)
                    self.twin.feedback_weights.clamp_(self.weight_floor, self.weight_ceiling)

                # Count how many weights actually changed
                fw_changes = (self.twin.forward_weights.data - old_fw).abs() > 1e-6
                fb_changes = (self.twin.feedback_weights.data - old_fb).abs() > 1e-6
                epoch_weight_changes += fw_changes.sum().item() + fb_changes.sum().item()

            avg_loss = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0
            loss_history.append(avg_loss)

            if verbose:
                print(f"  Epoch {epoch+1:3d}/{epochs} | "
                      f"Avg Loss: {avg_loss:.6f} | "
                      f"Weights adjusted: {int(epoch_weight_changes)}")

            # Early stopping: if loss is negligibly small, we've converged
            if avg_loss < 1e-6:
                if verbose:
                    print(f"\n  Converged at epoch {epoch+1}!")
                break

        # --- COMPILE RESULTS ---
        final_weights = {}
        weight_drift = {}

        # Forward edges
        for i in range(len(self.twin.forward_src)):
            src_name = self.twin.node_names[self.twin.forward_src[i].item()]
            tgt_name = self.twin.node_names[self.twin.forward_tgt[i].item()]
            key = (src_name, tgt_name)
            final_w = self.twin.forward_weights[i].item()
            seed_w = self.seed_forward[i].item()
            final_weights[key] = round(final_w, 4)

            drift = final_w - seed_w
            if abs(drift) > 1e-4:
                weight_drift[key] = {
                    "seed": round(seed_w, 4),
                    "final": round(final_w, 4),
                    "drift": round(drift, 4),
                    "drift_pct": round(drift / seed_w * 100, 1) if seed_w > 0 else 0.0,
                }

        # Feedback edges
        for i in range(len(self.twin.feedback_src)):
            src_name = self.twin.node_names[self.twin.feedback_src[i].item()]
            tgt_name = self.twin.node_names[self.twin.feedback_tgt[i].item()]
            key = (src_name, tgt_name)
            final_w = self.twin.feedback_weights[i].item()
            seed_w = self.seed_feedback[i].item()
            final_weights[key] = round(final_w, 4)

            drift = final_w - seed_w
            if abs(drift) > 1e-4:
                weight_drift[key] = {
                    "seed": round(seed_w, 4),
                    "final": round(final_w, 4),
                    "drift": round(drift, 4),
                    "drift_pct": round(drift / seed_w * 100, 1) if seed_w > 0 else 0.0,
                }

        converged = loss_history[-1] < 0.01 if loss_history else False

        return {
            "final_weights": final_weights,
            "weight_drift": weight_drift,
            "loss_history": [round(l, 6) for l in loss_history],
            "total_samples": len(training_data),
            "convergence_achieved": converged,
        }

    # =================================================================
    # UTILITY: GET WEIGHT DRIFT REPORT
    # =================================================================
    def get_drift_report(self) -> list:
        """
        Return a sorted list of edges ranked by how much they drifted
        from their original seed weights.

        Useful for understanding which causal relationships in THIS specific
        server differ most from industry averages.
        """
        drift_list = []

        # Forward edges
        for i in range(len(self.twin.forward_src)):
            src_name = self.twin.node_names[self.twin.forward_src[i].item()]
            tgt_name = self.twin.node_names[self.twin.forward_tgt[i].item()]
            seed_w = self.seed_forward[i].item()
            current_w = self.twin.forward_weights[i].item()
            drift = current_w - seed_w

            drift_list.append({
                "edge": f"{src_name} -> {tgt_name}",
                "seed_weight": round(seed_w, 4),
                "current_weight": round(current_w, 4),
                "drift": round(drift, 4),
                "drift_pct": round(drift / seed_w * 100, 1) if seed_w > 0 else 0.0,
            })

        # Feedback edges
        for i in range(len(self.twin.feedback_src)):
            src_name = self.twin.node_names[self.twin.feedback_src[i].item()]
            tgt_name = self.twin.node_names[self.twin.feedback_tgt[i].item()]
            seed_w = self.seed_feedback[i].item()
            current_w = self.twin.feedback_weights[i].item()
            drift = current_w - seed_w

            drift_list.append({
                "edge": f"{src_name} -> {tgt_name}",
                "seed_weight": round(seed_w, 4),
                "current_weight": round(current_w, 4),
                "drift": round(drift, 4),
                "drift_pct": round(drift / seed_w * 100, 1) if seed_w > 0 else 0.0,
            })

        # Sort by absolute drift, largest first
        drift_list.sort(key=lambda x: abs(x["drift"]), reverse=True)
        return drift_list

    # =================================================================
    # UTILITY: RESET WEIGHTS TO SEED
    # =================================================================
    def reset_to_seed(self):
        """Reset all edge weights back to their original seed values and reinitialize optimizer."""
        with torch.no_grad():
            self.twin.forward_weights.copy_(self.seed_forward)
            self.twin.feedback_weights.copy_(self.seed_feedback)

        # Reinitialize the optimizer — old momentum/adaptive state is invalid after reset
        self.optimizer = torch.optim.Adam(self.twin.parameters(), lr=self.learning_rate)
        self.training_history = []
