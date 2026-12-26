//
// Created by Robert Nickel on 1/8/23.
//
#include "gtest/gtest.h"
#include "../include/mathhelper.h"
#include "../include/network.h"


class NetworkTestSuite : public ::testing::Test {
protected:
    typedef std::vector<float> f_vec;
    virtual void SetUp() {
        networkSizes.emplace_back(2,Neuron::SIGMOID);
        networkSizes.emplace_back(4,Neuron::SIGMOID);
        networkSizes.emplace_back(1,Neuron::SIGMOID);
        testNetwork = new Network(networkSizes);

        // Make xor training data
        trainingInputs.push_back(0);
        trainingInputs.push_back(0);
        correctOuputs.push_back(0);
        trainingPairs.emplace_back(trainingInputs,correctOuputs);
        trainingInputs.clear();
        correctOuputs.clear();

        trainingInputs.push_back(0);
        trainingInputs.push_back(1);
        correctOuputs.push_back(1);
        trainingPairs.emplace_back(trainingInputs,correctOuputs);
        trainingInputs.clear();
        correctOuputs.clear();

        trainingInputs.push_back(1);
        trainingInputs.push_back(0);
        correctOuputs.push_back(1);
        trainingPairs.emplace_back(trainingInputs,correctOuputs);
        trainingInputs.clear();
        correctOuputs.clear();

        trainingInputs.push_back(1);
        trainingInputs.push_back(1);
        correctOuputs.push_back(0);
        trainingPairs.emplace_back(trainingInputs,correctOuputs);
    }
    virtual void TearDown() {
        networkSizes.clear();
        delete testNetwork;
    }

    Network* testNetwork;
    std::vector<std::pair<int,int>> networkSizes;
    // For training once
    std::vector<float> trainingInputs;
    std::vector<float> correctOuputs;

    // For training multiple epochs
    std::vector<std::pair<f_vec,f_vec>> trainingPairs;
};

TEST_F(NetworkTestSuite, TestTraining) {
    std::cout << "Testing Network::train()" << std::endl;

    float learningRate = 0.5;
    float momentum = 0.5;
    testNetwork->train(trainingPairs,learningRate,momentum,5000);

    ASSERT_GE(0.3,testNetwork->getError());
}

TEST_F(NetworkTestSuite, TestTrainingOnce) {
    std::cout << "Testing Network::train_once()" << std::endl;

    float learningRate = 0.5;
    float momentum = 0.5;
    for(int i = 0;i < 5000;i++){
        for(std::pair<f_vec,f_vec> &trainingPair:trainingPairs){
            testNetwork->train_once(trainingPair,learningRate,momentum);
        }
    }
    std::cout << "Error: " << testNetwork->getError() << std::endl;

    ASSERT_GE(0.3,testNetwork->getError());
}

TEST_F(NetworkTestSuite, TestFeedForward) {
    // Train first since each TEST_F gets a fresh untrained Network
    testNetwork->train(trainingPairs, 0.5, 0.5, 5000);

    // Set threshold for test
    float threshold = 0.3;
    // Run feed forward test for all training pairs
    for(std::pair<f_vec,f_vec> &trainingPair:trainingPairs){
        f_vec predictions = testNetwork->predict(trainingPair.first);
        // Only one ouput neuron so we can use [0], xor network
        if(trainingPair.second[0] == 0.0f){
            std::cout << trainingPair.first[0] << " " << trainingPair.first[1] << " -> " << predictions[0] << " < " << trainingPair.second[0]+threshold << std::endl;
            GTEST_ASSERT_LT(predictions[0],trainingPair.second[0]+threshold);
        }else{
            std::cout << trainingPair.first[0] << " " << trainingPair.first[1] << " -> " << predictions[0] << " > " << trainingPair.second[0]-threshold << std::endl;
            GTEST_ASSERT_GT(predictions[0],trainingPair.second[0]-threshold);
        }
    }
}