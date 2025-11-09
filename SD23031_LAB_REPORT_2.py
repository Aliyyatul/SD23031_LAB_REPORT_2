import random
from typing import List, Tuple
import streamlit as st

POP_SIZE = 300         # 1) population size
GENES    = 80          # 3) length of each individual
TARGET_ONES = 50       # 2) optimum at 50 ones
MAX_FIT  = 80          # 4) return value 80 when ones==50
GENERATIONS = 50       # 5) number of generations


CROSSOVER_RATE = 0.9
MUTATION_RATE  = 1.0 / GENES     # flip ~1 bit per child on average
TOURNAMENT_K   = 3


def fitness(individual: List[int]) -> int:
    ones = sum(individual)
    # Peak is exactly at 50 ones; maximum 80; falls off linearly with distance from 50
    return MAX_FIT - abs(ones - TARGET_ONES)


def random_individual() -> List[int]:
    return [random.randint(0, 1) for _ in range(GENES)]

def tournament_select(pop: List[List[int]]) -> List[int]:
    cand = random.sample(pop, TOURNAMENT_K)
    best = max(cand, key=fitness)
    return best.copy()

def single_point_crossover(p1: List[int], p2: List[int]) -> Tuple[List[int], List[int]]:
    if random.random() > CROSSOVER_RATE:
        return p1.copy(), p2.copy()
    point = random.randint(1, GENES - 1)
    c1 = p1[:point] + p2[point:]
    c2 = p2[:point] + p1[point:]
    return c1, c2

def mutate(ind: List[int]) -> None:
    for i in range(GENES):
        if random.random() < MUTATION_RATE:
            ind[i] ^= 1  # bit flip in-place

def evolve(pop: List[List[int]]) -> Tuple[List[List[int]], dict]:
    stats = {"best_fit": [], "best_ones": [], "best_ind": []}
    for g in range(GENERATIONS):
        # Record stats
        best = max(pop, key=fitness)
        stats["best_fit"].append(fitness(best))
        stats["best_ones"].append(sum(best))
        stats["best_ind"].append(best.copy())

        # Elitism: keep the best
        new_pop = [best.copy()]

        # Fill rest with selected, crossed, mutated children
        while len(new_pop) < POP_SIZE:
            p1, p2 = tournament_select(pop), tournament_select(pop)
            c1, c2 = single_point_crossover(p1, p2)
            mutate(c1); mutate(c2)
            new_pop.append(c1)
            if len(new_pop) < POP_SIZE:
                new_pop.append(c2)

        pop = new_pop
    return pop, stats


st.set_page_config(page_title="Genetic Algorithm: Bit Pattern", layout="wide")
st.title("Genetic Algorithm: Generate an 80-bit Pattern (Peak at 50 Ones)")
st.caption("Parameters fixed per lab brief: population=300, length=80, generations=50, fitness=80 at 50 ones.")

colA, colB, colC = st.columns(3)
with colA:
    st.write("**Population size**:", POP_SIZE)
with colB:
    st.write("**Gene length**:", GENES)
with colC:
    st.write("**Generations**:", GENERATIONS)

seed_input = st.text_input("Random seed (optional, for reproducibility)", value="")
run_btn = st.button("Run Genetic Algorithm", type="primary")

if run_btn:
    if seed_input.strip():
        try:
            random.seed(int(seed_input.strip()))
        except:
            random.seed(seed_input.strip())
    # initial population
    population = [random_individual() for _ in range(POP_SIZE)]
    final_pop, stats = evolve(population)

    best_ind = stats["best_ind"][-1]
    best_fit = stats["best_fit"][-1]
    best_ones = stats["best_ones"][-1]
    best_bits = "".join(map(str, best_ind))

    st.subheader("Results")
    st.write(f"**Best fitness (should reach ≤ {MAX_FIT}):** {best_fit}")
    st.write(f"**Number of ones in best individual (target {TARGET_ONES}):** {best_ones}")
    st.code(best_bits, language="text")

    # Chart fitness over generations
    st.line_chart({"Best fitness": stats["best_fit"]}, height=240)

    # Download best individual as a text file
    st.download_button(
        label="Download best bitstring",
        data=best_bits,
        file_name="best_individual.txt",
        mime="text/plain"
    )

    # Short explanation
    with st.expander("What the fitness means"):
        st.markdown(
            f"- Fitness = **{MAX_FIT} - |ones - {TARGET_ONES}|**\n"
            f"- Max occurs at exactly **{TARGET_ONES} ones** → fitness **{MAX_FIT}**.\n"
            f"- GA uses tournament selection (k={TOURNAMENT_K}), single-point crossover (p={CROSSOVER_RATE}), "
            f"and per-bit mutation (p≈{MUTATION_RATE:.4f})."
        )
else:
    st.info("Set an optional seed and click **Run Genetic Algorithm** to evolve the population.")
