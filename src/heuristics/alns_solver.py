"""
ALNS mathematical operators with Numba-accelerated hot paths and legacy compatibility.
"""
from __future__ import annotations

import math
import random
from copy import deepcopy

import numpy as np
import torch
from numba import njit


@njit(fastmath=True, cache=True)
def _jit_accept_simulated_annealing(candidate_fitness: float, current_fitness: float, temperature: float) -> bool:
    delta = candidate_fitness - current_fitness
    if delta > 0.0:
        return True
    if temperature <= 1e-4:
        return False
    return np.random.random() < np.exp(delta / temperature)


@njit(fastmath=True, cache=True)
def _jit_roulette_choice(available_nodes: np.ndarray, probs: np.ndarray, num_to_add: int) -> np.ndarray:
    n = len(available_nodes)
    if n == 0 or num_to_add <= 0:
        return np.empty(0, dtype=np.int64)

    safe_probs = probs.copy()
    prob_sum = np.sum(safe_probs)
    if prob_sum <= 0.0:
        safe_probs = np.ones(n, dtype=np.float32) / n
    else:
        safe_probs = safe_probs / prob_sum

    cdf = np.cumsum(safe_probs)
    chosen_mask = np.zeros(n, dtype=np.bool_)
    out = np.empty(min(num_to_add, n), dtype=np.int64)
    count = 0

    while count < len(out):
        r = np.random.random()
        idx = np.searchsorted(cdf, r, side="left")
        if idx >= n:
            idx = n - 1
        if chosen_mask[idx]:
            continue
        chosen_mask[idx] = True
        out[count] = available_nodes[idx]
        count += 1

        safe_probs[idx] = 0.0
        prob_sum = np.sum(safe_probs)
        if prob_sum <= 0.0:
            break
        safe_probs = safe_probs / prob_sum
        cdf = np.cumsum(safe_probs)

    return out[:count]


class ALNSOperators:
    @staticmethod
    def _is_multiphase_solution(solution: list[int] | list[list[int]]) -> bool:
        return bool(solution) and isinstance(solution[0], (list, tuple, np.ndarray))

    @staticmethod
    def _normalize_solution(solution: list[int] | list[list[int]]) -> tuple[list[list[int]], bool]:
        multiphase = ALNSOperators._is_multiphase_solution(solution)
        if multiphase:
            normalized = [list(phase) for phase in solution]  # type: ignore[arg-type]
        else:
            flat_solution = [int(node) for node in solution]  # type: ignore[arg-type]
            normalized = [flat_solution[:1], flat_solution[1:], []]
        while len(normalized) < 3:
            normalized.append([])
        return normalized, multiphase

    @staticmethod
    def _denormalize_solution(solution: list[list[int]], multiphase: bool) -> list[int] | list[list[int]]:
        if multiphase:
            return solution
        return [node for phase in solution for node in phase]

    @staticmethod
    def destroy_random(solution: list[int] | list[list[int]], num_to_remove: int, protected_hub: int = None) -> list[int] | list[list[int]]:
        normalized, multiphase = ALNSOperators._normalize_solution(solution)
        destroyed = deepcopy(normalized)
        available_to_remove: list[tuple[int, int]] = []
        for phase_idx, phase_nodes in enumerate(destroyed):
            for node in phase_nodes:
                if node != protected_hub:
                    available_to_remove.append((phase_idx, node))

        random.shuffle(available_to_remove)
        for phase_idx, node in available_to_remove[:num_to_remove]:
            destroyed[phase_idx].remove(node)

        return ALNSOperators._denormalize_solution(destroyed, multiphase)

    @staticmethod
    def repair_with_gnn_roulette(solution: list[int] | list[list[int]], financial_scores: np.ndarray | torch.Tensor, num_to_add: int) -> list[int] | list[list[int]]:
        normalized, multiphase = ALNSOperators._normalize_solution(solution)
        new_solution = deepcopy(normalized)
        used_nodes = {int(node) for phase in new_solution for node in phase}
        available_list = [n for n in range(len(financial_scores)) if int(n) not in used_nodes]

        if not available_list or num_to_add <= 0:
            return ALNSOperators._denormalize_solution(new_solution, multiphase)

        available_array = np.asarray(available_list, dtype=np.int64)
        if isinstance(financial_scores, torch.Tensor):
            probs_array = financial_scores[available_array].detach().cpu().numpy().astype(np.float32).reshape(-1)
        else:
            probs_array = np.asarray(financial_scores[available_array], dtype=np.float32).reshape(-1)

        selected = _jit_roulette_choice(available_array, probs_array, int(num_to_add)).tolist()
        phase_count = len(new_solution)
        for node in selected:
            target_phase = random.randint(0, phase_count - 1)
            new_solution[target_phase].append(int(node))

        return ALNSOperators._denormalize_solution(new_solution, multiphase)

    @staticmethod
    def accept_simulated_annealing(candidate_fitness: float, current_fitness: float, temperature: float) -> bool:
        try:
            return _jit_accept_simulated_annealing(float(candidate_fitness), float(current_fitness), float(temperature))
        except Exception:
            delta = candidate_fitness - current_fitness
            if delta > 0:
                return True
            if temperature <= 1e-4:
                return False
            try:
                return random.random() < math.exp(delta / temperature)
            except OverflowError:
                return False
