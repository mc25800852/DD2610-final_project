# Sharing calibration information in ReCalX

This is the extension branch. These derivations specialize standard convex optimization and shrinkage arguments to perturbation-specific temperature calibration; they are not claims of a new general mathematical principle.

## 1. Estimator and assumptions

Freeze the classifier and the mean-replacement baseline. A calibration set contains n unique labeled original cases. For each case, retain its label across B severities and R randomly generated masks. Repeats are dependent observations of that case, not nR independent labels.

Let beta_b = 1/T_b be the inverse temperature. The scaled probabilities are softmax(beta_b z). For a fixed pooled target a, fit each severity by minimizing

    F_b(beta; D, a) = mean over original cases and masks of CE(softmax(beta z), y)
                     + lambda/2 * (beta-a)^2,
    beta in [0.2,20].

The interval matches official T in [0.05,5]. The pooled target is fitted on all severity predictions, with equal weight for each original case and severity. It is refitted inside each training fold. Cross-validation selects lambda using entire original cases as fold units, then refits on the complete calibration set. The log-temperature penalty in the initial proposal is replaced by an inverse-temperature penalty; these are different regularized objectives.

## 2. Convexity and existence

For one fixed logit vector z and label y,

    ell(beta) = log sum_c exp(beta z_c) - beta z_y.
    ell'(beta) = E_{p_beta}[z] - z_y.
    ell''(beta) = Var_{p_beta}(z) >= 0.

Thus the NLL is convex in inverse temperature. Adding lambda>0 yields a lambda-strongly convex one-dimensional objective. On the closed bounded interval a minimizer exists and is unique. At lambda=0 there is a convex fit; uniqueness is not promised, for example with constant logits. The implementation solves the monotone derivative, with explicit checks for boundary minima.

Positive beta preserves the ranking of classes for every fixed perturbed input. It does not preserve probability differences, feature rankings or explanations. As lambda tends to infinity the solution approaches the feasible pooled target. The lambda=0 objective is ordinary independent binned temperature scaling with the same bounds.

## 3. Calibration-sample stability

Assume all logit ranges max_c z_c - min_c z_c are at most L on the cases and explanation coalitions under consideration. The derivative of one loss has absolute value at most L. Replacing one ORIGINAL calibration case, including all its masks, therefore changes the derivative of the mean loss by at most 2L/n.

For a fixed target a and lambda>0, strong monotonicity gives

    |beta_hat_b(D,a) - beta_hat_b(D',a)| <= 2L/(lambda n).

Proof: the derivative perturbation is at most 2L/n and the regularized derivative increases at least lambda per unit change. The same conclusion holds at constrained optima by the monotonicity of the interval normal cone.

The pooled target is estimated in the actual experiment. For fixed data, the minimizer is 1-Lipschitz in its target: differentiating an interior optimum gives d beta_hat / d a = lambda/(ell''+lambda) in [0,1]; interval projection preserves the bound. A triangle inequality consequently yields

    max_b |beta_hat_b(D,a_D)-beta_hat_b(D',a_D')|
        <= 2L/(lambda n) + |a_D-a_D'|.

This additional term matters: increasing shrinkage does NOT eliminate uncertainty in an estimated shared target. Nor does strong convexity alone imply smaller population NLL or calibration error. The bound holds for a FIXED positive lambda. It does not automatically cover data-dependent CV selection, especially when CV selects lambda=0; that complete selection procedure is evaluated empirically.

## 4. Consequence for exact Shapley stability

Hold the classifier, baseline, explained case and target class fixed. For a coalition S, let v_D(S) be its calibrated probability. Since

    d p_c / d beta = p_c (z_c - E_p[z]),

its absolute derivative is at most L. Therefore max_S |v_D(S)-v_D'(S)| is at most L times the maximum inverse-temperature difference.

Exact Shapley values average weighted differences v(S union {j})-v(S), with nonnegative weights summing to one. If every coalition value changes by at most epsilon, then

    |phi_j(D)-phi_j(D')| <= 2 epsilon
      <= 4 L^2/(lambda n) + 2 L |a_D-a_D'|.

This is a conditional attribution-STABILITY bound for neighboring calibration sets. It is not a bound on fidelity to a true explanation, causal importance, or a guarantee that regularization helps. The empirical experiment separately evaluates remove-and-retrain fidelity. Exact coalition enumeration avoids Monte Carlo attribution noise on Electricity's seven features.

## 5. Local bias and variance

At an interior population optimum beta_star, approximate the empirical NLL by a quadratic with positive curvature H around an approximately unbiased independent estimator beta_tilde of variance v. For a FIXED target a:

    beta_hat_lambda approximately w beta_tilde + (1-w) a,
    w = H/(H+lambda).
    MSE approximately w^2 v + (1-w)^2 (a-beta_star)^2.

For 0<w<1, this is smaller than v exactly when

    (1-w) (a-beta_star)^2 < (1+w) v.

The approximation predicts a benefit when individual estimates are noisy and the target is appropriate, and a loss when the target is strongly biased. It is a local approximation, not a distribution-free theorem. Boundary estimates and substantial finite-sample MLE bias need separate empirical treatment.

For an estimated target A with mean a, variance v_A and covariance c with beta_tilde, the corresponding expression is

    MSE approximately w^2 v + (1-w)^2 [v_A+(a-beta_star)^2]
                      + 2 w (1-w) c.

The covariance cannot be discarded because the pooled and per-bin estimates share data. The controlled experiment reports actual MSE across independent simulated datasets, rather than treating this simplified expression as an exact risk guarantee.

## 6. Predictions to test

1. Similar true bin parameters: pooling can reduce variance and modest/strong shrinkage should often help.
2. Different true bin parameters: excessive pooling can introduce harmful bias, especially with more labels.
3. A CV-selected method may mitigate, but is not guaranteed to avoid, harmful shrinkage with very few labels.
4. Improved calibration-sample or feature-rank stability need not improve explanation fidelity.

The simulator deliberately isolates the statistical mechanism. It has independent labels per bin and must not be presented as a full model of feature masking. The Electricity experiment reuses each original label across masks and evaluates the full explanation pipeline.

## Sources

- Decker, Tresp and Buettner, ReCalX, NeurIPS 2025: https://arxiv.org/abs/2511.10439
- Guo et al., On Calibration of Modern Neural Networks, ICML 2017: https://proceedings.mlr.press/v70/guo17a.html
- The extension's estimator, stability calculation and simulations above are project analysis, distinct from statements attributed to those papers.
