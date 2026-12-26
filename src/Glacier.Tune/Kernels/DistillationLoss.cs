namespace Glacier.Tune.Kernels;

using System;
using System.Buffers;
using System.Threading.Tasks;

/// <summary>
/// Divergence objective for Generalized Knowledge Distillation (<c>GKD</c>, arXiv:2306.13649).
/// </summary>
public enum DistillationDivergence
{
    /// <summary>Mode-covering forward KL divergence <c>KL(P_T || Q_S)</c>.</summary>
    ForwardKl = 0,

    /// <summary>Mode-seeking reverse KL divergence <c>KL(Q_S || P_T)</c> (ideal for on-policy student rollouts).</summary>
    ReverseKl = 1,

    /// <summary>Generalized Jensen-Shannon divergence <c>beta * KL(P_T || M_beta) + (1 - beta) * KL(Q_S || M_beta)</c>.</summary>
    GeneralizedJsd = 2
}

/// <summary>
/// Knowledge-distillation and hidden-state alignment losses with exact analytical gradients.
/// </summary>
public static class DistillationLoss
{
    /// <summary>
    /// Computes blended temperature-scaled Logit KL divergence <c>alpha * tau^2 * KL(P_T || Q_S)</c>
    /// plus optional next-token Cross-Entropy <c>(1 - alpha) * NLL(z_S, target)</c>, writing <c>dStudentLogits</c>.
    /// </summary>
    public static double ComputeLogitKlAndCe(
        ReadOnlySpan<float> studentLogits,
        ReadOnlySpan<float> teacherLogits,
        ReadOnlySpan<int> targetTokens,
        int numTokens,
        int vocabSize,
        float temperature,
        float kdAlpha,
        Span<float> dStudentLogits)
        => ComputeGkdLogitDivergenceAndCe(
            studentLogits,
            teacherLogits,
            targetTokens,
            numTokens,
            vocabSize,
            temperature,
            kdAlpha,
            dStudentLogits,
            DistillationDivergence.ForwardKl,
            jsdBeta: 0.5f);

    /// <summary>
    /// Computes Generalized Knowledge Distillation (<c>GKD</c>) logit divergence (<c>ForwardKl</c>,
    /// <c>ReverseKl</c>, or <c>GeneralizedJsd</c> with mixing parameter <paramref name="jsdBeta"/>)
    /// scaled by <c>tau^2</c> plus optional next-token Cross-Entropy, writing exact analytical
    /// gradients into <paramref name="dStudentLogits"/>.
    /// </summary>
    public static double ComputeGkdLogitDivergenceAndCe(
        ReadOnlySpan<float> studentLogits,
        ReadOnlySpan<float> teacherLogits,
        ReadOnlySpan<int> targetTokens,
        int numTokens,
        int vocabSize,
        float temperature,
        float kdAlpha,
        Span<float> dStudentLogits,
        DistillationDivergence divergence = DistillationDivergence.GeneralizedJsd,
        float jsdBeta = 0.5f)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numTokens);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(vocabSize);
        if (temperature <= 0.0f || !float.IsFinite(temperature))
            throw new ArgumentOutOfRangeException(nameof(temperature));
        if (divergence == DistillationDivergence.GeneralizedJsd && (jsdBeta < 0.0f || jsdBeta > 1.0f || !float.IsFinite(jsdBeta)))
            throw new ArgumentOutOfRangeException(nameof(jsdBeta), "JSD mixing parameter beta must be in [0, 1].");

        int total = checked(numTokens * vocabSize);
        if (studentLogits.Length < total || teacherLogits.Length < total || dStudentLogits.Length < total)
            throw new ArgumentException("Logit buffer lengths do not match numTokens * vocabSize.");

        kdAlpha = Math.Clamp(kdAlpha, 0.0f, 1.0f);
        bool hasTargets = !targetTokens.IsEmpty && kdAlpha < 1.0f;
        int validTargets = 0;
        if (hasTargets)
        {
            for (int t = 0; t < numTokens; t++)
            {
                if ((uint)targetTokens[t] < (uint)vocabSize)
                    validTargets++;
            }
            if (validTargets == 0) hasTargets = false;
        }

        double invTemp = 1.0 / temperature;
        double klWeight = hasTargets ? kdAlpha : 1.0;
        double ceWeight = hasTargets ? (1.0 - kdAlpha) : 0.0;

        if (numTokens > 1 && total >= 16_384)
        {
            double[] tokenLosses = new double[numTokens];
            unsafe
            {
                fixed (float* pZT = teacherLogits)
                fixed (float* pZS = studentLogits)
                fixed (float* pDZ = dStudentLogits)
                fixed (int* pTgt = targetTokens)
                {
                    nint ztAddr = (nint)pZT;
                    nint zsAddr = (nint)pZS;
                    nint dzAddr = (nint)pDZ;
                    nint tgtAddr = (nint)pTgt;

                    Parallel.For(
                        0,
                        numTokens,
                        () => (PT: ArrayPool<double>.Shared.Rent(vocabSize), QS: ArrayPool<double>.Shared.Rent(vocabSize)),
                        (t, _, scratch) =>
                        {
                            int off = t * vocabSize;
                            var zT = new ReadOnlySpan<float>((float*)ztAddr + off, vocabSize);
                            var zS = new ReadOnlySpan<float>((float*)zsAddr + off, vocabSize);
                            var dzS = new Span<float>((float*)dzAddr + off, vocabSize);
                            int targetTok = hasTargets ? ((int*)tgtAddr)[t] : -1;
                            tokenLosses[t] = ComputeSingleTokenDivergenceAndCe(
                                zT, zS, dzS, targetTok, hasTargets, validTargets,
                                numTokens, vocabSize, temperature, invTemp, klWeight, ceWeight,
                                divergence, jsdBeta, scratch.PT, scratch.QS);
                            return scratch;
                        },
                        scratch =>
                        {
                            ArrayPool<double>.Shared.Return(scratch.PT);
                            ArrayPool<double>.Shared.Return(scratch.QS);
                        });
                }
            }

            double sum = 0.0;
            for (int t = 0; t < numTokens; t++)
                sum += tokenLosses[t];
            return sum;
        }

        double[] pT = ArrayPool<double>.Shared.Rent(vocabSize);
        double[] qS = ArrayPool<double>.Shared.Rent(vocabSize);
        try
        {
            double totalLoss = 0.0;
            for (int t = 0; t < numTokens; t++)
            {
                int off = t * vocabSize;
                ReadOnlySpan<float> zT = teacherLogits.Slice(off, vocabSize);
                ReadOnlySpan<float> zS = studentLogits.Slice(off, vocabSize);
                Span<float> dzS = dStudentLogits.Slice(off, vocabSize);
                int targetTok = hasTargets ? targetTokens[t] : -1;
                totalLoss += ComputeSingleTokenDivergenceAndCe(
                    zT, zS, dzS, targetTok, hasTargets, validTargets,
                    numTokens, vocabSize, temperature, invTemp, klWeight, ceWeight,
                    divergence, jsdBeta, pT, qS);
            }
            return totalLoss;
        }
        finally
        {
            ArrayPool<double>.Shared.Return(pT);
            ArrayPool<double>.Shared.Return(qS);
        }
    }

    private static double LogSumExp2(double a, double b)
    {
        if (double.IsNegativeInfinity(a)) return b;
        if (double.IsNegativeInfinity(b)) return a;
        double hi = a >= b ? a : b;
        double lo = a >= b ? b : a;
        return hi + Log1p(Math.Exp(lo - hi));
    }

    private static double Log1p(double x)
    {
        if (x == 0.0) return 0.0;
        double u = 1.0 + x;
        if (u == 1.0) return x;
        return Math.Log(u) * (x / (u - 1.0));
    }

    private static double ComputeSingleTokenDivergenceAndCe(
        ReadOnlySpan<float> zT,
        ReadOnlySpan<float> zS,
        Span<float> dzS,
        int target,
        bool hasTargets,
        int validTargets,
        int numTokens,
        int vocabSize,
        float temperature,
        double invTemp,
        double klWeight,
        double ceWeight,
        DistillationDivergence divergence,
        float jsdBeta,
        double[] pT,
        double[] qS)
    {
        int argMaxT = 0;
        double maxRawT = zT[0];
        int argMaxS = 0;
        double maxRawS = zS[0];
        for (int v = 1; v < vocabSize; v++)
        {
            if (zT[v] > maxRawT)
            {
                maxRawT = zT[v];
                argMaxT = v;
            }
            if (zS[v] > maxRawS)
            {
                maxRawS = zS[v];
                argMaxS = v;
            }
        }

        double maxT = maxRawT * invTemp;
        double maxS = maxRawS * invTemp;

        double sumOtherT = 0.0;
        double sumOtherS = 0.0;
        for (int v = 0; v < vocabSize; v++)
        {
            if (v != argMaxT)
            {
                double et = Math.Exp(zT[v] * invTemp - maxT);
                pT[v] = et;
                sumOtherT += et;
            }
            else
            {
                pT[v] = 1.0;
            }

            if (v != argMaxS)
            {
                double es = Math.Exp(zS[v] * invTemp - maxS);
                qS[v] = es;
                sumOtherS += es;
            }
            else
            {
                qS[v] = 1.0;
            }
        }

        double logZOffsetT = Log1p(sumOtherT);
        double logZOffsetS = Log1p(sumOtherS);
        double invSumT = 1.0 / (1.0 + sumOtherT);
        double invSumS = 1.0 / (1.0 + sumOtherS);
        double divToken = 0.0;
        double gradDivScale = klWeight * temperature / numTokens;

        if (divergence == DistillationDivergence.ForwardKl)
        {
            for (int v = 0; v < vocabSize; v++)
            {
                double pt = (v == argMaxT) ? invSumT : pT[v] * invSumT;
                double qs = (v == argMaxS) ? invSumS : qS[v] * invSumS;
                if (pt > 0.0)
                {
                    double logPt = (zT[v] * invTemp - maxT) - logZOffsetT;
                    double logQs = (zS[v] * invTemp - maxS) - logZOffsetS;
                    divToken += pt * (logPt - logQs);
                }

                double diff = (v == argMaxS && v == argMaxT)
                    ? (sumOtherT - sumOtherS) * invSumS * invSumT
                    : (qs - pt);
                dzS[v] = (float)(gradDivScale * diff);
            }
        }
        else if (divergence == DistillationDivergence.ReverseKl)
        {
            // Pass 1: D_RKL(Q || P) = sum_v Q_v * (log Q_v - log P_v)
            for (int v = 0; v < vocabSize; v++)
            {
                double qs = (v == argMaxS) ? invSumS : qS[v] * invSumS;
                if (qs > 0.0)
                {
                    double logPt = (zT[v] * invTemp - maxT) - logZOffsetT;
                    double logQs = (zS[v] * invTemp - maxS) - logZOffsetS;
                    divToken += qs * (logQs - logPt);
                }
            }

            // Pass 2: d(tau^2 * D_RKL) / d(zS_v) = tau * Q_v * ((log Q_v - log P_v) - D_RKL)
            for (int v = 0; v < vocabSize; v++)
            {
                double qs = (v == argMaxS) ? invSumS : qS[v] * invSumS;
                if (qs > 0.0)
                {
                    double logPt = (zT[v] * invTemp - maxT) - logZOffsetT;
                    double logQs = (zS[v] * invTemp - maxS) - logZOffsetS;
                    dzS[v] = (float)(gradDivScale * qs * ((logQs - logPt) - divToken));
                }
                else
                {
                    dzS[v] = 0.0f;
                }
            }
        }
        else
        {
            // Generalized beta-JSD: beta * KL(P || M) + (1 - beta) * KL(Q || M), M = beta * P + (1 - beta) * Q
            // Degenerate endpoints beta=0 or beta=1 produce identically 0 JSD and 0 gradient.
            double beta = jsdBeta;
            double oneMinusBeta = 1.0 - beta;
            if (beta <= 0.0 || oneMinusBeta <= 0.0)
            {
                dzS.Clear();
            }
            else
            {
                double logBeta = Math.Log(beta);
                double logOneMinusBeta = Math.Log(oneMinusBeta);
                double klPM = 0.0;
                double klQM = 0.0;

                for (int v = 0; v < vocabSize; v++)
                {
                    double pt = (v == argMaxT) ? invSumT : pT[v] * invSumT;
                    double qs = (v == argMaxS) ? invSumS : qS[v] * invSumS;
                    double logPt = (zT[v] * invTemp - maxT) - logZOffsetT;
                    double logQs = (zS[v] * invTemp - maxS) - logZOffsetS;
                    double logM = LogSumExp2(logBeta + logPt, logOneMinusBeta + logQs);

                    if (pt > 0.0) klPM += pt * (logPt - logM);
                    if (qs > 0.0) klQM += qs * (logQs - logM);
                }

                divToken = beta * klPM + oneMinusBeta * klQM;

                // Exact gradient: d(tau^2 * JSD_beta) / d(zS_v) = tau * (1 - beta) * Q_v * ((log Q_v - log M_v) - KL(Q || M))
                double jsdGradScale = gradDivScale * oneMinusBeta;
                for (int v = 0; v < vocabSize; v++)
                {
                    double qs = (v == argMaxS) ? invSumS : qS[v] * invSumS;
                    if (qs > 0.0)
                    {
                        double logPt = (zT[v] * invTemp - maxT) - logZOffsetT;
                        double logQs = (zS[v] * invTemp - maxS) - logZOffsetS;
                        double logM = LogSumExp2(logBeta + logPt, logOneMinusBeta + logQs);
                        dzS[v] = (float)(jsdGradScale * qs * ((logQs - logM) - klQM));
                    }
                    else
                    {
                        dzS[v] = 0.0f;
                    }
                }
            }
        }

        double loss = klWeight * (temperature * (double)temperature / numTokens) * divToken;

        if (hasTargets && (uint)target < (uint)vocabSize)
        {
            double sumOtherRawS = 0.0;
            for (int v = 0; v < vocabSize; v++)
            {
                if (v != argMaxS)
                {
                    double e = Math.Exp(zS[v] - maxRawS);
                    qS[v] = e;
                    sumOtherRawS += e;
                }
                else
                {
                    qS[v] = 1.0;
                }
            }

            double invRawSum = 1.0 / (1.0 + sumOtherRawS);
            double nll = Log1p(sumOtherRawS) - (zS[target] - maxRawS);
            loss += (ceWeight / validTargets) * nll;

            double gradCeScale = ceWeight / validTargets;
            for (int v = 0; v < vocabSize; v++)
            {
                double g;
                if (v == target && v == argMaxS)
                {
                    g = -sumOtherRawS * invRawSum;
                }
                else
                {
                    double prob = qS[v] * invRawSum;
                    g = prob - (v == target ? 1.0 : 0.0);
                }
                dzS[v] += (float)(gradCeScale * g);
            }
        }

        return loss;
    }

    /// <summary>
    /// Computes weighted Hidden-State MSE + Cosine distance loss and exact analytical gradient <c>dStudentHidden</c>.
    /// </summary>
    public static double ComputeHiddenMseAndCosine(
        ReadOnlySpan<float> studentHidden,
        ReadOnlySpan<float> teacherHidden,
        int numTokens,
        int hiddenSize,
        float mseWeight,
        float cosineWeight,
        Span<float> dStudentHidden)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(numTokens);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hiddenSize);

        int total = checked(numTokens * hiddenSize);
        if (studentHidden.Length < total || teacherHidden.Length < total || dStudentHidden.Length < total)
            throw new ArgumentException("Hidden buffer lengths do not match numTokens * hiddenSize.");

        dStudentHidden.Slice(0, total).Clear();

        double mseScale = (double)mseWeight / total;
        double mseGradScale = 2.0 * mseWeight / total;
        double cosScale = (double)cosineWeight / numTokens;
        double totalLoss = 0.0;

        for (int t = 0; t < numTokens; t++)
        {
            int off = t * hiddenSize;
            double dot = 0.0;
            double normSSq = 0.0;
            double normTSq = 0.0;
            double diffSq = 0.0;

            for (int h = 0; h < hiddenSize; h++)
            {
                double s = studentHidden[off + h];
                double r = teacherHidden[off + h];
                double d = s - r;
                diffSq += d * d;
                dot += s * r;
                normSSq += s * s;
                normTSq += r * r;

                if (mseWeight != 0.0f)
                    dStudentHidden[off + h] = (float)(mseGradScale * d);
            }

            totalLoss += mseScale * diffSq;

            if (cosineWeight != 0.0f)
            {
                const double eps = 1e-8;
                double normS = Math.Sqrt(normSSq + eps);
                double normT = Math.Sqrt(normTSq + eps);
                double denom = normS * normT;
                double cos = dot / denom;
                totalLoss += cosScale * (1.0 - cos);

                // d(1 - cos)/d(s_h) = -(r_h / (||s||*||t||) - cos * s_h / ||s||^2)
                double invDenom = 1.0 / denom;
                double cosOverNormSSq = cos / (normSSq + eps);
                for (int h = 0; h < hiddenSize; h++)
                {
                    double s = studentHidden[off + h];
                    double r = teacherHidden[off + h];
                    double gCos = cosScale * (cosOverNormSSq * s - r * invDenom);
                    dStudentHidden[off + h] += (float)gCos;
                }
            }
        }

        return totalLoss;
    }
}
