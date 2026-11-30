using System;
using System.IO;

namespace Neironki.NeuroNet
{
    class InputLayer
    {
        //поля
        private double[,] trainset;
        private double[,] testset;

        //свойства 
        public double[,] Trainset { get => trainset; }
        public double[,] Testset { get => testset; }

        public InputLayer(NetworkMode nm)
        {
            string path = AppDomain.CurrentDomain.BaseDirectory;
            string[] tmpArrStr;
            string[] tmpStr;

            switch (nm)
            {
                case NetworkMode.Train:
                    tmpArrStr = File.ReadAllLines(path + "train.txt");
                    trainset = new double[tmpArrStr.Length, 16];

                    for (int i = 0; i < tmpArrStr.Length; i++)
                    {
                        tmpStr = tmpArrStr[i].Split(' ');

                        for (int j = 0; j < 16; j++)
                        {
                            trainset[i, j] = double.Parse(tmpStr[j]);
                        }
                    }
                    // Перемешиваем строки после загрузки
                    Shuffling_Array_Rows(trainset);
                    break;

                case NetworkMode.Test:
                    tmpArrStr = File.ReadAllLines(path + "test.txt");
                    testset = new double[tmpArrStr.Length, 16];

                    for (int i = 0; i < tmpArrStr.Length; i++)
                    {
                        tmpStr = tmpArrStr[i].Split(' ');

                        for (int j = 0; j < 16; j++)
                        {
                            testset[i, j] = double.Parse(tmpStr[j]);
                        }
                    }
                    break;
            }
        }

        // Перетасовка строк массива методом Фишера-Йетса. Fisher-Yates method.
        public void Shuffling_Array_Rows(double[,] arr)
        {
            int j; // номер случайно выбранной строки
            Random random = new Random(); // генератор псевдослучайных чисел
            int rows = arr.GetLength(0);  // количество строк
            int cols = arr.GetLength(1);  // количество столбцов

            for (int i = rows - 1; i > 0; i--)
            {
                j = random.Next(i + 1); // случайный индекс от 0 до i включительно

                // меняем местами строки i и j поэлементно
                for (int k = 0; k < cols; k++)
                {
                    double tmp = arr[i, k];
                    arr[i, k] = arr[j, k];
                    arr[j, k] = tmp;
                }
            }
        }
    }
}

