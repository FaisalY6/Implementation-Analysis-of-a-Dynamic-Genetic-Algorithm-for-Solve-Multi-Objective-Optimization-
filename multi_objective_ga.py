import itertools
import os
import random

f1 = [(1, (1, 0)), (1, (0, 2)), (-2, (0, 1)), (1, (0, 0))]
f2 = [(-1, (3, 0)), (3, (2, 0)), (-3.5, (1, 0)), (1, (0, 2)), (-2, (0, 1)), (5, (0, 0))]
OBJECTIVES = [f1, f2]

BOUNDS = [(0.0, 2.0), (0.0, 2.0)]
CONSTRAINTS = []

MAX_ITERATION = 200
POP_SIZE = 60
NUM_EPSILON_STEPS = 25
NUM_WEIGHT_STEPS = 24
SEED = 42

HERE = os.path.dirname(os.path.abspath(__file__))


def poly_eval(poly, x):
    total = 0.0
    for coef, exps in poly:
        term = coef
        for xi, e in zip(x, exps):
            if e:
                term *= xi ** e
        total += term
    return total


def penalised_cost(x, f, constraints, penalty, use_linear_penalty=True):
    if use_linear_penalty:
        v_lin = sum(max(0.0, poly_eval(h, x)) for h in constraints)
        v_sq = sum(max(0.0, poly_eval(h, x)) ** 2 for h in constraints)
        return poly_eval(f, x) + penalty * (v_lin + v_sq)
    violation = sum(max(0.0, poly_eval(h, x)) ** 2 for h in constraints)
    return poly_eval(f, x) + penalty * violation


def clip(x, bounds):
    return [min(max(xi, lo), hi) for xi, (lo, hi) in zip(x, bounds)]


def tournament(pop, costs, k=3):
    best = min(random.sample(range(len(pop)), k), key=lambda i: costs[i])
    return pop[best]


def genetic_algorithm(f, bounds, constraints=(), max_iter=MAX_ITERATION,
                      pop_size=POP_SIZE, crossover_rate=0.9, mutation_rate=0.1,
                      mutation_scale=0.1, penalty=1e4, elite=2,
                      dynamic=True, seed=None):
    if seed is not None:
        random.seed(seed)

    pop = [[random.uniform(lo, hi) for lo, hi in bounds] for _ in range(pop_size)]
    history = []
    param_log = []

    best_so_far = float("inf")
    stagnation = 0
    stagnation_limit = 15

    for gen in range(max_iter):
        progress = gen / max(1, max_iter - 1)

        if dynamic:
            cur_mut_rate = 0.30 - 0.22 * progress
            cur_mut_scale = 0.18 * ((0.005 / 0.18) ** progress)
            cur_cx_rate = 0.75 + 0.20 * progress
            cur_penalty = penalty * (10.0 ** (2.0 * progress))

            if stagnation >= stagnation_limit:
                cur_mut_rate = min(0.55, cur_mut_rate * 2.0)
                cur_mut_scale = min(0.20, cur_mut_scale * 3.0)
                cur_cx_rate = max(0.50, cur_cx_rate - 0.20)
        else:
            cur_mut_rate = mutation_rate
            cur_mut_scale = mutation_scale
            cur_cx_rate = crossover_rate
            cur_penalty = penalty

        costs = [
            penalised_cost(x, f, constraints, cur_penalty, use_linear_penalty=dynamic)
            for x in pop
        ]
        order = sorted(range(pop_size), key=lambda i: costs[i])
        gen_best = costs[order[0]]
        history.append(gen_best)
        param_log.append((gen, cur_cx_rate, cur_mut_rate, cur_mut_scale, cur_penalty))

        if gen_best < best_so_far - 1e-6:
            best_so_far = gen_best
            stagnation = 0
        else:
            stagnation += 1

        new_pop = [pop[i][:] for i in order[:elite]]
        while len(new_pop) < pop_size:
            p1, p2 = tournament(pop, costs), tournament(pop, costs)
            if random.random() < cur_cx_rate:
                a = random.random()
                child = [a * u + (1.0 - a) * v for u, v in zip(p1, p2)]
            else:
                child = p1[:]
            for j, (lo, hi) in enumerate(bounds):
                if random.random() < cur_mut_rate:
                    child[j] += random.gauss(0.0, cur_mut_scale * (hi - lo))
            new_pop.append(clip(child, bounds))
        pop = new_pop

    final_penalty = penalty * 100.0 if dynamic else penalty
    final_costs = [
        penalised_cost(x, f, constraints, final_penalty, use_linear_penalty=dynamic)
        for x in pop
    ]
    best = pop[min(range(pop_size), key=lambda i: final_costs[i])]
    feasible = all(poly_eval(h, best) <= 1e-5 for h in constraints)
    return best, poly_eval(f, best), feasible, history, param_log


def dominates(a, b, tol=1e-9):
    return (
        all(u <= v + tol for u, v in zip(a, b))
        and any(u < v - tol for u, v in zip(a, b))
    )


def pareto_filter(solutions):
    unique = []
    for x, fv in solutions:
        if not any(
            all(abs(a - b) < 1e-4 for a, b in zip(fv, ufv))
            for _, ufv in unique
        ):
            unique.append((x, fv))
    return [
        (x, fv)
        for i, (x, fv) in enumerate(unique)
        if not any(
            dominates(unique[j][1], fv)
            for j in range(len(unique))
            if j != i
        )
    ]


def compute_epsilon_values(objectives, bounds, constraints, num_steps=NUM_EPSILON_STEPS,
                           dynamic=True, seed=SEED):
    m = len(objectives)
    payoff_x = []
    payoff_f = []

    for i, obj in enumerate(objectives):
        x_star, _, _, _, _ = genetic_algorithm(
            obj, bounds, constraints, dynamic=dynamic, seed=seed + i
        )
        payoff_x.append(x_star)
        payoff_f.append([poly_eval(f, x_star) for f in objectives])

    eps_lists = []
    ranges = []
    for k in range(1, m):
        col = [row[k] for row in payoff_f]
        f_min = min(col)
        f_max = max(col)
        ranges.append((f_min, f_max))
        if num_steps <= 1 or abs(f_max - f_min) < 1e-9:
            eps_lists.append([f_min])
        else:
            step = (f_max - f_min) / (num_steps - 1)
            eps_lists.append([f_min + s * step for s in range(num_steps)])

    return payoff_x, payoff_f, ranges, eps_lists


def run_epsilon_constraint(objectives, bounds, constraints, num_steps=NUM_EPSILON_STEPS,
                           dynamic=True, seed=SEED):
    n = len(bounds)
    payoff_x, payoff_f, ranges, eps_lists = compute_epsilon_values(
        objectives, bounds, constraints, num_steps=num_steps, dynamic=dynamic, seed=seed
    )

    candidates = []
    for x_star, fv in zip(payoff_x, payoff_f):
        if all(poly_eval(h, x_star) <= 1e-5 for h in constraints):
            candidates.append((x_star, fv))

    primary = objectives[0]
    run_id = 0
    feasible_count = 0
    total_runs = 0

    for eps_combo in itertools.product(*eps_lists):
        total_runs += 1
        eps_constraints = list(constraints)
        for k, eps_val in enumerate(eps_combo, start=1):
            eps_constraints.append(objectives[k] + [(-eps_val, (0,) * n)])

        x_sol, _, ok, _, _ = genetic_algorithm(
            primary, bounds, eps_constraints, dynamic=dynamic, seed=seed + 100 + run_id
        )
        run_id += 1
        if ok:
            feasible_count += 1
            fv = [poly_eval(f, x_sol) for f in objectives]
            candidates.append((x_sol, fv))

    pareto = sorted(pareto_filter(candidates), key=lambda p: p[1][0])
    return pareto, payoff_x, payoff_f, ranges, feasible_count, total_runs


def generate_weights(m, steps):
    if m == 1:
        yield (1.0,)
        return

    def compositions(total, parts):
        if parts == 1:
            yield (total,)
            return
        for i in range(total + 1):
            for rest in compositions(total - i, parts - 1):
                yield (i,) + rest

    for comp in compositions(steps, m):
        yield tuple(c / steps for c in comp)


def run_weighted_sum(objectives, bounds, constraints, steps=NUM_WEIGHT_STEPS,
                     dynamic=True, seed=SEED):
    candidates = []
    for idx, weights in enumerate(generate_weights(len(objectives), steps)):
        combined = []
        for w, obj in zip(weights, objectives):
            if w > 0:
                combined.extend([(w * coef, exps) for coef, exps in obj])

        x_sol, _, ok, _, _ = genetic_algorithm(
            combined, bounds, constraints, dynamic=dynamic, seed=seed + 500 + idx
        )
        if ok:
            fv = [poly_eval(f, x_sol) for f in objectives]
            candidates.append((x_sol, fv))

    pareto = sorted(pareto_filter(candidates), key=lambda p: p[1][0])
    return pareto


def save_results(pareto, n_vars, n_objs, full_path, obj_path):
    header = [f"x{i + 1}" for i in range(n_vars)] + [f"f{i + 1}" for i in range(n_objs)]
    with open(full_path, "w") as out_full, open(obj_path, "w") as out_obj:
        out_full.write(",".join(header) + "\n")
        for x, fv in pareto:
            out_full.write(",".join(f"{v:.6g}" for v in (list(x) + fv)) + "\n")
            out_obj.write(",".join(f"{v:.6g}" for v in fv) + "\n")


def print_table(title, pareto, n_vars, n_objs):
    print(f"\n{title} ({len(pareto)} Pareto-optimal points)")
    header = [f"x{i + 1}" for i in range(n_vars)] + [f"f{i + 1}" for i in range(n_objs)]
    print("  ".join(f"{h:>9}" for h in header))
    for x, fv in pareto:
        row = list(x) + fv
        print("  ".join(f"{v:9.4f}" for v in row))


def main():
    n_vars = len(BOUNDS)
    n_objs = len(OBJECTIVES)

    pareto_eps, payoff_x, payoff_f, ranges, feas_dyn, total_runs = run_epsilon_constraint(
        OBJECTIVES, BOUNDS, CONSTRAINTS, num_steps=NUM_EPSILON_STEPS, dynamic=True, seed=SEED
    )

    print("Payoff Table (computed using Dynamic GA):")
    for i, (x_star, fv) in enumerate(zip(payoff_x, payoff_f)):
        x_str = ", ".join(f"{v:.4f}" for v in x_star)
        f_str = ", ".join(f"{v:.4f}" for v in fv)
        print(f"  Min f{i + 1}: x = ({x_str}) -> F = ({f_str})")

    print("\nComputed Epsilon Ranges:")
    for k, (lo, hi) in enumerate(ranges, start=2):
        print(f"  f{k}: [{lo:.4f}, {hi:.4f}] ({NUM_EPSILON_STEPS} grid points)")

    print(f"\nDynamic GA Epsilon-Constraint Feasible Subproblems: {feas_dyn}/{total_runs}")
    print_table("Dynamic GA - Epsilon-Constraint Pareto Front", pareto_eps, n_vars, n_objs)

    save_results(
        pareto_eps,
        n_vars,
        n_objs,
        os.path.join(HERE, "pareto_eps_full.csv"),
        os.path.join(HERE, "pareto_eps_objectives.csv"),
    )

    pareto_static, _, _, _, feas_static, _ = run_epsilon_constraint(
        OBJECTIVES, BOUNDS, CONSTRAINTS, num_steps=NUM_EPSILON_STEPS, dynamic=False, seed=SEED
    )
    print(f"\nStatic GA Epsilon-Constraint Feasible Subproblems: {feas_static}/{total_runs}")
    print(f"Static GA Pareto-optimal points found: {len(pareto_static)}")

    save_results(
        pareto_static,
        n_vars,
        n_objs,
        os.path.join(HERE, "pareto_static_full.csv"),
        os.path.join(HERE, "pareto_static_objectives.csv"),
    )

    pareto_ws = run_weighted_sum(
        OBJECTIVES, BOUNDS, CONSTRAINTS, steps=NUM_WEIGHT_STEPS, dynamic=True, seed=SEED
    )
    print_table("Optional Extension - Weighted-Sum Pareto Front", pareto_ws, n_vars, n_objs)

    save_results(
        pareto_ws,
        n_vars,
        n_objs,
        os.path.join(HERE, "pareto_ws_full.csv"),
        os.path.join(HERE, "pareto_ws_objectives.csv"),
    )


if __name__ == "__main__":
    main()
