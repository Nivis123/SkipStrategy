using System;

public sealed class SkipStrategy : ISkipStrategy
{
    private const int SubjectCount = 6;
    private const int SemesterDays = 100;
    private const double Epsilon = 1e-12;

    private enum RuleKind : byte
    {
        Random50,
        CopyA,
        ExclusiveOrAB
    }

    private readonly struct Hypothesis
    {
        public readonly RuleKind Kind;
        public readonly int A;
        public readonly int B;
        public readonly double LogPrior;

        public Hypothesis(RuleKind kind, int a, int b, double logPrior)
        {
            Kind = kind;
            A = a;
            B = b;
            LogPrior = logPrior;
        }

        public double AskProbability(double[] yesterday)
        {
            return Kind switch
            {
                RuleKind.Random50 => 0.5,
                RuleKind.CopyA => yesterday[A],
                RuleKind.ExclusiveOrAB =>
                    yesterday[A] * (1.0 - yesterday[B]) +
                    (1.0 - yesterday[A]) * yesterday[B],
                _ => 0.5
            };
        }
    }

    private static readonly Hypothesis[] Hypotheses = BuildHypotheses();

    public string Name => "Bayesian Safe Learning Strategy";

    public bool[] DecideDay(int day, IReadOnlyStudentHistory history)
    {
        if (history is null)
            throw new ArgumentNullException(nameof(history));
        
        int currentDay = Math.Clamp(day, 1, SemesterDays);

        var askProbability = new double[currentDay + 1][];
        askProbability[0] = new double[SubjectCount]; 

        int previousSkips = 0;

        for (int d = 1; d < currentDay; d++)
        {
            var probabilities = new double[SubjectCount];

            for (int s = 0; s < SubjectCount; s++)
            {
                Subject subject = (Subject)s;
                bool attended = history.Attended(d, subject);

                if (!attended)
                {
                    probabilities[s] = 0.5;
                    previousSkips++;
                    continue;
                }

                bool? wasAsked = history.WasAsked(d, subject);
                probabilities[s] = wasAsked.HasValue
                    ? (wasAsked.Value ? 1.0 : 0.0)
                    : 0.5;
            }

            askProbability[d] = probabilities;
        }

        var todayAskProbability = new double[SubjectCount];
        double[] yesterday = askProbability[currentDay - 1];

        for (int teacher = 0; teacher < SubjectCount; teacher++)
        {
            todayAskProbability[teacher] =
                InferTeacherProbability(teacher, currentDay, history, askProbability, yesterday);
        }
        
        double guaranteedBase = SemesterDays + previousSkips;
        double bestUtility = guaranteedBase;
        int bestMask = 0;
        int bestSkipCount = 0;

        for (int mask = 1; mask < (1 << SubjectCount); mask++)
        {
            double survivalProbability = 1.0;
            int skipCount = 0;

            for (int s = 0; s < SubjectCount; s++)
            {
                if ((mask & (1 << s)) == 0)
                    continue;

                skipCount++;
                survivalProbability *= 1.0 - todayAskProbability[s];
            }

            double utility = survivalProbability * (guaranteedBase + skipCount);
            
            if (utility > bestUtility + Epsilon ||
                (Math.Abs(utility - bestUtility) <= Epsilon && skipCount > bestSkipCount))
            {
                bestUtility = utility;
                bestMask = mask;
                bestSkipCount = skipCount;
            }
        }

        var decision = new bool[SubjectCount];
        for (int s = 0; s < SubjectCount; s++)
            decision[s] = (bestMask & (1 << s)) == 0;

        return decision;
    }

    private static double InferTeacherProbability(
        int teacher,
        int currentDay,
        IReadOnlyStudentHistory history,
        double[][] askProbability,
        double[] yesterday)
    {
        Span<double> logWeights = stackalloc double[Hypotheses.Length];

        for (int h = 0; h < Hypotheses.Length; h++)
            logWeights[h] = Hypotheses[h].LogPrior;

        for (int d = 1; d < currentDay; d++)
        {
            Subject subject = (Subject)teacher;

            if (!history.Attended(d, subject))
                continue;

            bool? observation = history.WasAsked(d, subject);
            if (!observation.HasValue)
                continue;

            double[] previousDay = askProbability[d - 1];
            double observedValue = observation.Value ? 1.0 : 0.0;

            for (int h = 0; h < Hypotheses.Length; h++)
            {
                double p = Hypotheses[h].AskProbability(previousDay);
                double likelihood = observation.Value ? p : 1.0 - p;
                
                logWeights[h] += Math.Log(Math.Max(likelihood, 1e-12));
            }
        }

        double maxLogWeight = double.NegativeInfinity;
        for (int h = 0; h < Hypotheses.Length; h++)
            if (logWeights[h] > maxLogWeight)
                maxLogWeight = logWeights[h];

        double totalWeight = 0.0;
        double weightedAskProbability = 0.0;

        for (int h = 0; h < Hypotheses.Length; h++)
        {
            double weight = Math.Exp(logWeights[h] - maxLogWeight);
            totalWeight += weight;
            weightedAskProbability += weight * Hypotheses[h].AskProbability(yesterday);
        }

        if (totalWeight <= 0.0)
            return 0.5;

        return Math.Clamp(weightedAskProbability / totalWeight, 0.0, 1.0);
    }

    private static Hypothesis[] BuildHypotheses()
    {
        var result = new Hypothesis[1 + SubjectCount + SubjectCount * (SubjectCount - 1)];
        int index = 0;

        result[index++] = new Hypothesis(
            RuleKind.Random50, -1, -1, Math.Log(1.0 / 3.0));

        double copyPrior = 1.0 / 3.0 / SubjectCount;
        for (int a = 0; a < SubjectCount; a++)
        {
            result[index++] = new Hypothesis(
                RuleKind.CopyA, a, -1, Math.Log(copyPrior));
        }

        double xorPrior = 1.0 / 3.0 /
            (SubjectCount * (SubjectCount - 1));

        for (int a = 0; a < SubjectCount; a++)
        {
            for (int b = 0; b < SubjectCount; b++)
            {
                if (a == b)
                    continue;

                result[index++] = new Hypothesis(
                    RuleKind.ExclusiveOrAB, a, b, Math.Log(xorPrior));
            }
        }

        return result;
    }
}
