using static System.Math;

namespace Neironki.NeuroNet
{
    class Neuron
    {
        private NeuronType type;
        private double[] weights;
        private double[] inputs;
        private double output;
        private double derivative;

        private double a = 1d;

        public double[] Weights { get => weights; set => weights = value; }
        public double[] Inputs {  get => inputs; set => inputs = value;}

        public double Output{ get => output; }

        public double Derivative { get => derivative; }

        public Neuron(double[]memoryWeights, NeuronType typeNeuron)
        {
            type = typeNeuron;
            weights= memoryWeights;
        }

        public void Activator(double[] i)
        {
            inputs = i;

            double sum = weights[0];

            for (int j = 0; j < inputs.Length; j++)
            {
                sum += inputs[j] * weights[j + 1];
            }

            switch (type)
            {
                case NeuronType.Midden:
                    output = Logist(sum);
                    derivative = Logist_Derivativator(sum);
                    break;
                case NeuronType.Output:
                    output = Exp(sum);
                    break;
            }
        }

        private double Logist(double sum)
        {
            return 1.0 / (1.0 + Exp(-a * sum));
        }
        private double Logist_Derivativator(double sum)
        {
            double f = Logist(sum);
            return a * f * (1.0 - f);
        }
    }
}
