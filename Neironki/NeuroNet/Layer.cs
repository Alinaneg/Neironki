using System;
using System.IO;
using System.Windows.Forms;

namespace Neironki.NeuroNet
{
    abstract class Layer
    {
        protected string name_Layer;
        string pathDirWeights;
        string pathFileWeights;
        protected int numofneurons;
        protected int numofprevneurons;
        protected const double learningrate = 0.27;
        protected const double momentum = 0.282;
        protected double[,] lastdeltaweights;
        protected Neuron[] neurons;

        public double[] Data
        {
            set
            {
                for (int i = 0; i < numofneurons; i++)
                {
                    neurons[i].Activator(value);
                }
            }
        }

        protected Layer(int non, int nopn, NeuronType nt, string nm_Layer)
        {
            numofneurons = non;
            numofprevneurons = nopn;
            neurons = new Neuron[non];
            name_Layer = nm_Layer;
            pathDirWeights = AppDomain.CurrentDomain.BaseDirectory + "memory\\";
            pathFileWeights = pathDirWeights + name_Layer + "_memory.csv";
            lastdeltaweights = new double[non, nopn + 1];
            double[,] Weights;

            if (File.Exists(pathFileWeights))
            {
                Weights = WeightInitialize(MemoryMode.GET, pathFileWeights);
            }
            else
            {
                Directory.CreateDirectory(pathDirWeights);
                Weights = WeightInitialize(MemoryMode.INIT, pathFileWeights);
            }

            for (int i = 0; i < non; i++)
            {
                double[] tmp_weights = new double[nopn + 1];
                for (int j = 0; j < nopn + 1; j++)
                {
                    tmp_weights[j] = Weights[i, j];
                }
                neurons[i] = new Neuron(tmp_weights, nt);
            }
        }

        public double[,] WeightInitialize(MemoryMode mm, string path)
        {
            char[] delim = new char[] { ';', ' ' };
            string tmpStr;
            string[] tmpStrWeights;
            double[,] weights = new double[numofneurons, numofprevneurons + 1];

            switch (mm)
            {
                case MemoryMode.GET:
                    tmpStrWeights = File.ReadAllLines(path);
                    string[] memory_elemnt;
                    for (int i = 0; i < numofneurons; i++)
                    {
                        memory_elemnt = tmpStrWeights[i].Split(delim);
                        for (int j = 0; j < numofprevneurons + 1; j++)
                        {
                            weights[i, j] = double.Parse(memory_elemnt[j].Replace(',', '.'),
                                System.Globalization.CultureInfo.InvariantCulture);
                        }
                    }
                    break;

                case MemoryMode.SET:
                    tmpStrWeights = new string[numofneurons];

                    if (!File.Exists(path))
                    {
                        MessageBox.Show("!!! В Н И М А Н И Е !!!\nФайл " + name_Layer + "_memory.csv синаптических весов " +
                                        "\nНЕ НАЙДЕН!!!\nПосле нажатия кнопки ОК автоматически создастся отсутствующий файл, и все данные будут потеряны.",
                                        "Внимание", MessageBoxButtons.OK, MessageBoxIcon.Exclamation);
                    }

                    for (int i = 0; i < numofneurons; i++)
                    {
                        tmpStr = neurons[i].Weights[0].ToString();
                        for (int j = 1; j < numofprevneurons + 1; j++)
                        {
                            tmpStr += delim[0] + neurons[i].Weights[j].ToString();
                        }
                        tmpStrWeights[i] = tmpStr;
                    }

                    File.WriteAllLines(path, tmpStrWeights);
                    break;

                case MemoryMode.INIT:
                    MessageBox.Show("!!! ВНИМАНИЕ !!! \nФайл " + name_Layer + "_memory.csv" + " синаптических весов\nНЕ НАЙДЕН!!! \n после нажатияя кнопки ОК автоматически проинизилизируются веса и создастс отсутствующий файл, " + "нейросеть вернётся к исходному  состоянию новорожденности, и потребуется обучать её ЗАНОВО.", "Внимание", MessageBoxButtons.OK, MessageBoxIcon.Exclamation);
                    Random random = new Random(1416775892);

                    double tmpRatio;
                    double tmpShift;
                    double[] tmpArr = new double[numofprevneurons + 1];
                    tmpStrWeights = new string[numofneurons];

                    // Один нейрон имеет numofprevneurons весов + 1 порог = столько связей
                    int totalConnections = numofprevneurons + 1;

                    double k = 1.0;

                    if (numofprevneurons == 15)
                        k = 2.7764167791081;
                    else if (numofprevneurons == 71)
                        k = 3.565891574106897;

                    double targetVariance = k * k / Math.Sqrt(totalConnections);

                    double b = Math.Sqrt(3.0 * targetVariance);

                    tmpRatio = 2.0 * b;   // ширина диапазона
                    tmpShift = b;         // сдвиг влево, чтобы получить [-b, +b]

                    for (int i = 0; i < numofneurons; i++)
                    {
                        double sum = 0.0;

                        for (int j = 1; j < totalConnections; j++)
                        {
                            tmpArr[j] = tmpRatio * random.NextDouble() - tmpShift;
                            sum += tmpArr[j];
                        }

                        if (numofprevneurons == 15 || numofprevneurons == 71)
                            tmpArr[0] = -0.6918348598661939 * sum;
                        else
                            tmpArr[0] = tmpRatio * random.NextDouble() - tmpShift;

                        string weightLine = tmpArr[0].ToString();

                        for (int j = 1; j < totalConnections; j++)
                        {
                            weightLine += delim[0] + tmpArr[j].ToString();
                        }

                        tmpStrWeights[i] = weightLine;

                        for (int j = 0; j < totalConnections; j++)
                        {
                            weights[i, j] = tmpArr[j];
                        }
                    }

                    File.WriteAllLines(path, tmpStrWeights);
                    break;
            }

            return weights;
        }

        abstract public void Recognize(Network net, Layer nextLayer);
        abstract public double[] BackwardPass(double[] stuff);
    }
}