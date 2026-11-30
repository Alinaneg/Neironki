using System;

namespace Neironki.NeuroNet
{
    class Network
    {
        private InputLayer input_layer = null;
        private HiddenLayer hidden_layer1 = new HiddenLayer(71, 15, NeuronType.Midden, nameof(hidden_layer1));
        private HiddenLayer hidden_layer2 = new HiddenLayer(31, 71, NeuronType.Midden, nameof(hidden_layer2));
        private OutputLayer output_layer = new OutputLayer(10, 31, NeuronType.Output, nameof(output_layer));

        private double[] fact = new double[10];
        private double[] e_error_avr;

        public double[] Fact { get => fact; }
        public double[] E_error_avr { get => e_error_avr; set => e_error_avr = value; }

        public Network() { }

        public void ForwardPass(double[] netInput)
        {
            hidden_layer1.Data = netInput;
            hidden_layer1.Recognize(null, hidden_layer2);
            hidden_layer2.Recognize(null, output_layer);
            output_layer.Recognize(this, null);
        }

     
        public void Train(Network net) 
        {
            input_layer = new InputLayer(NetworkMode.Train); // инициализация входного слоя, формирование множества обучающих образов

            int epoches = 10;       // количество эпох обучения
            double tmpSumError;      // временная переменная суммы ошибок
            double[] errors;         // вектор (массив) сигнала ошибки выходного слоя
            double[] temp_gsums1;    // вектор градиента 1-го скрытого слоя
            double[] temp_gsums2;    // вектор градиента 2-го скрытого слоя

            e_error_avr = new double[epoches];
            for (int k = 0; k < epoches; k++) // перебор эпох обучения
            {
                e_error_avr[k] = 0; // в начале каждой эпохи значение средней энергии ошибки эпохи обнуляется

                input_layer.Shuffling_Array_Rows(input_layer.Trainset); // перетасовка обучающей выборки методом Фишера-Йетса

                for (int i = 0; i < input_layer.Trainset.GetLength(0); i++) // цикл перебора обучающих примеров
                {
                    double[] tmpTrain = new double[15]; // обучающий образ
                    for (int j = 0; j < tmpTrain.Length; j++)
                        tmpTrain[j] = input_layer.Trainset[i, j + 1];

                    // прямой проход
                    ForwardPass(tmpTrain); // прямой проход обучающего образа

                    // вычисление ошибки по итерации
                    tmpSumError = 0; // для каждого обучающего образа среднее значение ошибки этого образа обнуляется
                    errors = new double[fact.Length]; // переопределение массива сигнала ошибки выходного слоя

                    for (int x = 0; x < errors.Length; x++)
                    {
                        if (x == input_layer.Trainset[i, 0]) // если номер выходного нейрона совпадает с желаемым откликом
                            errors[x] = 1.0 - fact[x];
                        else
                            errors[x] = -fact[x]; // errors[x] = 0.0 - fact[x];

                        tmpSumError += errors[x] * errors[x] / 2;
                    }

                    e_error_avr[k] += tmpSumError / errors.Length; // суммарное значение энергии ошибки k-ой эпохи

                    // обратный проход и коррекция весов 
                    temp_gsums2 = output_layer.BackwardPass(errors);
                    temp_gsums1 = hidden_layer2.BackwardPass(temp_gsums2);
                    hidden_layer1.BackwardPass(temp_gsums1);
                }

                e_error_avr[k] /= input_layer.Trainset.GetLength(0); // среднее значение энергии ошибки одной эпохи
            }

            input_layer = null; // обнуление (уборка) входного слоя

            // запись скорректированных весов в "память"
            hidden_layer1.WeightInitialize(MemoryMode.SET, nameof(hidden_layer1) + "_memory.csv");
            hidden_layer2.WeightInitialize(MemoryMode.SET, nameof(hidden_layer2) + "_memory.csv");
            output_layer.WeightInitialize(MemoryMode.SET, nameof(output_layer) + "_memory.csv");
        }
         public void Test()
        {
            input_layer = new InputLayer(NetworkMode.Test); // инициализация входного слоя, формирование множества обучающих образов

            int epoches = 2;       // количество эпох обучения
            double tmpSumError;      // временная переменная суммы ошибок
            double[] errors;         // вектор (массив) сигнала ошибки выходного слоя
            double[] temp_gsums1;    // вектор градиента 1-го скрытого слоя
            double[] temp_gsums2;    // вектор градиента 2-го скрытого слоя

            e_error_avr = new double[epoches];
            for (int k = 0; k < epoches; k++) // перебор эпох обучения
            {
                e_error_avr[k] = 0; // в начале каждой эпохи значение средней энергии ошибки эпохи обнуляется

                //input_layer.Shuffling_Array_Rows(input_layer.Trainset); // перетасовка обучающей выборки методом Фишера-Йетса

                for (int i = 0; i < input_layer.Testset.GetLength(0); i++) // цикл перебора обучающих примеров
                {
                    double[] tmpTest = new double[15]; // обучающий образ
                    for (int j = 0; j < tmpTest.Length; j++)
                        tmpTest[j] = input_layer.Testset[i, j + 1];

                    // прямой проход
                    ForwardPass(tmpTest); // прямой проход обучающего образа

                    // вычисление ошибки по итерации
                    tmpSumError = 0; // для каждого обучающего образа среднее значение ошибки этого образа обнуляется
                    errors = new double[fact.Length]; // переопределение массива сигнала ошибки выходного слоя

                    for (int x = 0; x < errors.Length; x++)
                    {
                        if (x == input_layer.Testset[i, 0]) // если номер выходного нейрона совпадает с желаемым откликом
                            errors[x] = 1.0 - fact[x];
                        else
                            errors[x] = -fact[x]; // errors[x] = 0.0 - fact[x];

                        tmpSumError += errors[x] * errors[x] / 2;
                    }

                    e_error_avr[k] += tmpSumError / errors.Length; // суммарное значение энергии ошибки k-ой эпохи
                }

                e_error_avr[k] /= input_layer.Testset.GetLength(0); // среднее значение энергии ошибки одной эпохи
            }
            input_layer = null;
        }
    }
}
