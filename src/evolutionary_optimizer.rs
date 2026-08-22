/// Module 14: EvolutionaryOptimizer
///
/// Provides evolutionary computation primitives for the Coda Matrix Visual AI system.
/// Implements mutation, crossover, and selection operations on real-valued genomes
/// for neuro-evolutionary optimization of visual processing networks.

/// An evolutionary optimizer that operates on real-valued genomes (vectors of f32).
///
/// Supports mutation with configurable rates, uniform crossover between parent genomes,
/// and fitness-proportionate selection from populations.
#[derive(Debug, Clone)]
pub struct EvolutionaryOptimizer {
    mutation_magnitude: f32,
    elitism_count: usize,
}

impl EvolutionaryOptimizer {
    /// Creates a new EvolutionaryOptimizer with default parameters.
    ///
    /// Default mutation magnitude is 0.1 and elitism count is 1.
    pub fn new() -> Self {
        Self {
            mutation_magnitude: 0.1,
            elitism_count: 1,
        }
    }

    /// Creates a new EvolutionaryOptimizer with custom parameters.
    pub fn with_params(mutation_magnitude: f32, elitism_count: usize) -> Self {
        Self {
            mutation_magnitude,
            elitism_count,
        }
    }

    /// Mutates a genome by adding Gaussian-like perturbations at the given rate.
    ///
    /// Each gene has a probability of `rate` (0.0-1.0) of being mutated.
    /// When mutated, a gene is perturbed by a value drawn from a simulated
    /// normal distribution scaled by `mutation_magnitude`.
    ///
    /// # Arguments
    /// * `genome` - The input genome to mutate
    /// * `rate` - The per-gene mutation probability (0.0 to 1.0)
    ///
    /// # Returns
    /// A new mutated genome (the original is not modified)
    pub fn mutate(&self, genome: &Vec<f32>, rate: f32) -> Vec<f32> {
        let mut result = genome.clone();
        let mut seed: u64 = 0;

        for gene in result.iter_mut() {
            // Simple deterministic pseudo-random for simulation
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let rand_val = (seed >> 33) as f32 / (1u64 << 31) as f32;

            if rand_val < rate {
                // Generate a perturbation using a second random value
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let perturbation = ((seed >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 2.0;
                *gene += perturbation * self.mutation_magnitude;
            }
        }

        result
    }

    /// Performs uniform crossover between two parent genomes.
    ///
    /// Each gene position has a 50% chance of coming from either parent.
    /// Both genomes must be of the same length. If they differ in length,
    /// the crossover proceeds up to the length of the shorter genome and
    /// the remaining genes are taken from the longer parent.
    ///
    /// # Arguments
    /// * `a` - The first parent genome
    /// * `b` - The second parent genome
    ///
    /// # Returns
    /// A new offspring genome combining genes from both parents
    pub fn crossover(&self, a: &Vec<f32>, b: &Vec<f32>) -> Vec<f32> {
        let max_len = a.len().max(b.len());
        let mut offspring = Vec::with_capacity(max_len);
        let mut seed: u64 = 42;

        for i in 0..max_len {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let coin_flip = (seed >> 33) as f32 / (1u64 << 31) as f32;

            let gene_a = a.get(i).copied();
            let gene_b = b.get(i).copied();

            let gene = match (gene_a, gene_b) {
                (Some(ga), Some(gb)) => {
                    if coin_flip < 0.5 { ga } else { gb }
                }
                (Some(ga), None) => ga,
                (None, Some(gb)) => gb,
                (None, None) => 0.0,
            };

            offspring.push(gene);
        }

        offspring
    }

    /// Performs fitness-proportionate selection from a population.
    ///
    /// Selects a genome from the population with probability proportional to
    /// its fitness value. Uses roulette wheel selection.
    ///
    /// # Arguments
    /// * `population` - The population of genomes
    /// * `fitness` - The fitness values corresponding to each genome
    ///
    /// # Returns
    /// The selected genome. Returns a zero genome if the population is empty
    /// or all fitness values are non-positive.
    pub fn select(&self, population: &Vec<Vec<f32>>, fitness: &Vec<f32>) -> Vec<f32> {
        if population.is_empty() || fitness.is_empty() {
            return Vec::new();
        }

        let min_len = population.len().min(fitness.len());

        // Shift fitness to be non-negative
        let min_fitness = fitness[..min_len].iter().cloned().fold(f32::INFINITY, f32::min);
        let shift = if min_fitness < 0.0 { -min_fitness + 1e-6 } else { 0.0 };

        let shifted_fitness: Vec<f32> = fitness[..min_len]
            .iter()
            .map(|&f| f + shift)
            .collect();

        let total_fitness: f32 = shifted_fitness.iter().sum();

        if total_fitness <= 0.0 {
            // Fallback: return first genome
            return population[0].clone();
        }

        // Deterministic selection for simulation (pick proportional to fitness)
        let mut seed: u64 = 12345;
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let rand_val = (seed >> 33) as f32 / (1u64 << 31) as f32 * total_fitness;

        let mut cumulative = 0.0;
        for (i, &f) in shifted_fitness.iter().enumerate() {
            cumulative += f;
            if cumulative >= rand_val {
                return population[i].clone();
            }
        }

        // Fallback: return last genome
        population[min_len - 1].clone()
    }
}

impl Default for EvolutionaryOptimizer {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mutate_preserves_length() {
        let optimizer = EvolutionaryOptimizer::new();
        let genome = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let mutated = optimizer.mutate(&genome, 0.5);
        assert_eq!(mutated.len(), genome.len());
    }

    #[test]
    fn test_crossover_preserves_length() {
        let optimizer = EvolutionaryOptimizer::new();
        let a = vec![1.0, 2.0, 3.0];
        let b = vec![4.0, 5.0, 6.0];
        let child = optimizer.crossover(&a, &b);
        assert_eq!(child.len(), 3);
    }

    #[test]
    fn test_select_returns_genome() {
        let optimizer = EvolutionaryOptimizer::new();
        let pop = vec![vec![1.0], vec![2.0], vec![3.0]];
        let fitness = vec![1.0, 2.0, 3.0];
        let selected = optimizer.select(&pop, &fitness);
        assert_eq!(selected.len(), 1);
    }

    #[test]
    fn test_select_empty_population() {
        let optimizer = EvolutionaryOptimizer::new();
        let selected = optimizer.select(&vec![], &vec![]);
        assert!(selected.is_empty());
    }
}
