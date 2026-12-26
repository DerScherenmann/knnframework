#include <algorithm>
#include "../include/mathhelper.h"
#include "../include/network.h"
#include "../include/neuron.h"
#include <map>
#include <iostream>
#include <future>
#include <string>
#include <fstream>
#include <utility>

#include <chrono>
#include <csignal>

Math math;

int averageTimeChange = 0;
int timesChange = 0;
int averageTimeBackprop = 0;
int timesBackprop = 0;
int averageTimeEpoch = 0;
int timesEpoch = 100;
int averageTimeForward = 0;
int timesForward = 100;

volatile int signalFlag;
// TODO maybe there is a better way
/**
 * Handles SIGINT and stops training
 */
void static_handleSignalInterrupt(int s){
    signalFlag = s;
}

/**
 * Constructs a neural network
 * @param sizes pair which holds layer size and m_activationFunction
 */
Network::Network(std::vector<std::pair<int,int>> &sizes) : numLayers(sizes.size()),sizes(sizes),m_error(1.0),m_errorFunction(SQUARED) {
    // Initialize signal catcher
    struct sigaction sigIntHandler;
    sigIntHandler.sa_handler = static_handleSignalInterrupt;
    sigemptyset(&sigIntHandler.sa_mask);
    sigIntHandler.sa_flags = 0;
    sigaction(SIGINT, &sigIntHandler, NULL);

	std::vector<Neuron*> neurons;

	//define our input neuron(s)
	for (int j = 0; j < sizes[0].first; j++) {
		//just set neuron m_activation to 0 bc we train it anyway
		neurons.push_back(new Neuron(math.rng(),Neuron::NEURON,sizes[0].second));
	}
	//biases are always at the last index
	neurons.push_back(new Neuron(1, Neuron::BIAS,Neuron::SIGMOID));
	neuronLayers.push_back(neurons);
	neurons.clear();

	//we need no biases here, bc no next layer after outputs
	//define our output neuron(s)
	for (int j = 0; j < sizes[numLayers-1].first; j++) {
		//just set neuron m_activation to 0 bc we train it anyway
		neurons.push_back(new Neuron(math.rng(), Neuron::NEURON,sizes[numLayers-1].second));
	}
	neuronLayers.push_back(neurons);
	neurons.clear();

	std::vector<std::vector<Neuron*>> hiddenLayers;
	//hidden layers (for loop is here unnecessary bc of 1 hidden layer)
	for (int i = 1; i < numLayers -1; i++) {
		hiddenLayers.resize(i);
		//iterate through neurons
		for (int j = 0; j < sizes[i].first; j++) {
			//just set neuron m_activation to 0 bc we train it anyway
			hiddenLayers[i - 1].push_back(new Neuron(math.rng(),Neuron::NEURON,sizes[i].second));
		}
		//add our bias
		hiddenLayers[i - 1].push_back(new Neuron(1, Neuron::BIAS,Neuron::SIGMOID));
	}

	for (std::vector<Neuron*> hiddenLayer : hiddenLayers){
        neuronLayers.insert(neuronLayers.end() - 1, hiddenLayer);
	}

    // Skip input layer because it has no weights from previous neurons
    for(int i = 1;i < neuronLayers.size();i++){
        for(int j = 0;j < neuronLayers[i].size();j++){
            if(neuronLayers[i][j]->getType() == Neuron::BIAS){
                continue;
            }
            // Initialize weights with random distribution
            std::vector<float> distributedVector = math.defVector(neuronLayers[i-1].size());
            neuronLayers[i][j]->getWeights().insert(neuronLayers[i][j]->getWeights().begin(),distributedVector.begin(),distributedVector.end());
            // Zero previous changes because we train from the beginning
            for(float f:distributedVector){
                neuronLayers[i][j]->getPreviousChangesToWeights().emplace_back(0);
            }
        }
    }

	hiddenLayers.clear();
}

/**
 * Trains a constructed network
 *
 * @param std::vector<std::pair<std::vector<float>, std::vector<float>>> &trainingData
 * @param float learning Rate as float between 0-1
 * @param float momentum as float between 0-1
 * @param int how many epochs to train on this network
 * @return 0 on sucess
 */
int Network::train(std::vector<std::pair<std::vector<float>, std::vector<float>>> &trainingData,float learningRate,float momentum, int epochsToTrain) {

	this->learningRate = learningRate;
	this->momentum = momentum;
    setEpochsToTrain(epochsToTrain);

	//do this epoch times
	//first we need to calculate the error
	std::vector<std::vector<Neuron*>> allOutputs;
	allOutputs.reserve(trainingData.size());

	for (int currentEpoch = 0; currentEpoch < epochsToTrain; currentEpoch++) {
        setCurrentEpoch(currentEpoch);
        if(signalFlag == 2){
            std::cout << "Interrupted trainging in Epoch: " << currentEpoch << std::endl;
            signalFlag = 0;
	        allOutputs.clear();
	        std::cout << "Last error: " << m_error << std::endl;
            return 0;
        }
        
		for (std::pair<std::vector<float>, std::vector<float>> &pair : trainingData) {

			//TODO improve performance of forward propagation
			//also set activations
			//add all highest outputs from training data together
			std::vector<Neuron*> networkOuput = feedForward(pair.first);

			//push back to later compare
			//allOutputs.emplace_back(networkOuput);

			//secondly we need to calculate m_delta for each neuron in the network (except input neurons), we are starting from behind
            //WARNING: changed to calculate input neurons as well as of implementation into CNN
			for (int i = neuronLayers.size()-1; i > 0; i--) {
				for (int j = 0; j < neuronLayers[i].size(); j++) {
                    Neuron* neuronToChange = neuronLayers[i][j];
                    if (neuronToChange->getType() == Neuron::BIAS) {
                        continue;
                    }
					//the networkOuput layer uses a different function, to calculate gradient from predicted values and should be values
					if (i == neuronLayers.size()-1) {
                        calculateError(neuronToChange,pair.second[j]);
					}
					else {
						float sum = 0;
						for (int k = 0; k < neuronLayers[i+1].size(); k++) {
							if(neuronLayers[i + 1][k]->getType() == Neuron::NEURON){
                                sum += neuronLayers[i+1][k]->getDelta() * neuronLayers[i+1][k]->getWeights()[j];
                            }
						}
						//m_delta = f'(m_sum)*m_sum(prevDeltas*weights)
                        neuronToChange->setDelta(neuronToChange->actPrime(neuronToChange->getSum()) * sum);
					}
				}
			}

			//we now can calculate the weights
			for (int i = 1; i < neuronLayers.size(); i++) {
				for (int j = 0; j < neuronLayers[i].size(); j++) {
                    Neuron* neuronToChange = neuronLayers[i][j];
                    if (neuronToChange->getType() == Neuron::BIAS) {
                        continue;
                    }
                    std::vector<float> &weights = neuronToChange->getWeights();
                    std::vector<float> &oldChanges = neuronToChange->getPreviousChangesToWeights();
					for (int k = 0; k < neuronLayers[i - 1].size(); k++) {
						float change = backPropMomentum(neuronToChange->getDelta(), neuronLayers[i - 1][k]->getActivation(), oldChanges[k]);
						oldChanges[k] = change;
						weights[k] += change;
					}
				}
			}
			// TODO add error calculation for whole network
            calcRMSE(pair, networkOuput);
		}

        if(currentEpoch == 0){
            std::cout << "First error: " << m_error << std::endl;
        }
	}

    std::cout << "Last error: " << m_error << std::endl;
	allOutputs.clear();

	return 0;
}

std::vector<Neuron*> Network::feedForward(std::vector<float> &testData) {

	//apply testData to Input Layer
	for (size_t i = 0; i < neuronLayers[0].size(); i++) {
            if(neuronLayers[0][i]->getType() == Neuron::NEURON){
                neuronLayers[0][i]->setActivation(testData[i]);
            }
	}

	for (size_t i = 1; i < neuronLayers.size(); i++) {
            for (size_t j = 0; j < neuronLayers[i].size(); j++) {
		        if (neuronLayers[i][j]->getType() == Neuron::NEURON) {
                    neuronLayers[i][j]->calculateActivation(neuronLayers[i - 1]);
                }
            }
	}
	//std::cout << neuronLayers[numLayers - 1][0].m_activation << std::endl;
	//return output
	return neuronLayers[numLayers-1];
}

/**
 * Get network output with given input
 * @param testData Network input
 * @return vector of network outputs
 */
std::vector<float> Network::predict(std::vector<float> &testData) {

	std::vector<Neuron*> output = feedForward(testData);
	std::vector<float> values;
	values.reserve(output.size());

	for (Neuron* neuron : output) {
		values.push_back(neuron->getActivation());
	}
	output.clear();
	return values;
}

/*
*	Training algorithms
*/
float Network::backProp(float deltaCurrent,float activationBefore) {
	//j -> i
	//learningrate * deltai * activationj
	float weightChange =  -1* learningRate * deltaCurrent * activationBefore;
	return weightChange;
}
//backpropagation with momentum
float Network::backPropMomentum(float deltaCurrent, float activationBefore, float &oldChange) {
    //j -> i
    //-1 * (1 - momentum) * learningrate * deltai * activationj + momentum * oldChange
    float weightChange = -1 * (1 - momentum) * learningRate * deltaCurrent * activationBefore + momentum * oldChange;
    return weightChange;
}

/**
 * Applies delta to Neuron.
 * In this function different error functions are listed and called if the corresponding network enum @Code{Network::errorFunction} is set.
 * Note that this only applies to the output layer. Do not confuse with whole network error.
 *
 * @param neuronToChange one neuron of the last layer which holds an output value
 * @param correctOutputs vector which holds the correct outputs from training data
 */
void Network::calculateError(Neuron* neuronToChange,float correctOuput){
    switch (m_errorFunction) {
        //m_delta = (a - y) * f'(m_sum)  <-- weighted input
        //           ^   ^-- correct
        //         neuron    output
        //         output
        case Network::errorFunctions::SQUARED:
            neuronToChange->setDelta(neuronToChange->actPrime(neuronToChange->getSum()) * (neuronToChange->getActivation() - correctOuput));
            break;
    }
}

/*
*	Error function(s) Note: Error is also found as Cost! These are the same things
*/
//mean quared error
void Network::calcMSE(std::vector<std::pair<std::vector<float>, std::vector<float>>> &trainingData, std::vector<std::vector<Neuron*>> &outputNeurons) {

	float error = 0;
	//ideals holds all ideal values in the training set/batch
	std::vector<std::vector<float>> ideals;

	//get our ideals list
	for (std::pair<std::vector<float>, std::vector<float>> batch : trainingData) {
		ideals.push_back(batch.second);
	}
	//mean sqared error = ((ideal1-output1)^2+(...)+(idealn-outputn)^2)/n
	//both vectors are for example 10 big so we can calculate an error. Ideals must be filles up with ideals for all neurons
	//for example ideals: {1,0,0,0,0,0,0,0,0,0} output: {0.9,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1}
	for (size_t i = 0; i < ideals.size(); i++) {
		for (size_t j = 0; j < ideals[i].size(); j++) {
			error += pow((ideals[i][j] - outputNeurons[i][j]->getActivation()), 2);
		}
	}
	//this is the mean squared error
	error = error / ideals.size();
	std::cout << "Error: " << error << std::endl;

    m_error = error;
}

//root mean sqared error
void Network::calcRMSE(std::pair<std::vector<float>, std::vector<float>> &trainingData, std::vector<Neuron*>  &outputNeurons) {

	float error = 0;

	//mean sqared error = ((ideal1-output1)^2+(...)+(idealn-outputn)^2)/n
	//both vectors are for example 10 big so we can calculate an error. Ideals must be filles up with ideals for all neurons
	//for example ideals: {1,0,0,0,0,0,0,0,0,0} output: {0.9,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1}
	for (size_t i = 0; i < trainingData.second.size(); i++) {
        error += pow((trainingData.second[i] - outputNeurons[i]->getActivation()), 2);
	}
	error = error / trainingData.second.size();
	//this is the root mean squared error
	error = sqrt(error);

	m_error = error;
}
//arctan error TODO


/**
 * Get highest value index from vector
 * @param outputValues
 * @return index of highest value
 */
int Network::highestPred(std::vector<float> &outputValues) {
	//get highest value
	std::vector<float>::iterator it = std::max_element(outputValues.begin(), outputValues.end());
	int index = std::distance(outputValues.begin(), it);

	return index;
}
/**
 * Save network weights and layout to file
 * @param filename NAme of the file to save to
 * @return 0 if successful
 */
int Network::save(std::string filename) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cout << "File could not be created!" << std::endl;
        return 1;
    }

    file << sizes.size() << "\n";
    for (size_t i = 0; i < sizes.size(); i++) {
        file << sizes[i].first << " " << sizes[i].second << "\n";
    }

    // Write incoming weights for every non-bias neuron after the input layer
    for (size_t i = 1; i < neuronLayers.size(); i++) {
        for (size_t j = 0; j < neuronLayers[i].size(); j++) {
            if (neuronLayers[i][j]->getType() == Neuron::BIAS) {
                continue;
            }
            for (float w : neuronLayers[i][j]->getWeights()) {
                file << w << " ";
            }
            file << "\n";
        }
    }
    return 0;
}

/**
 * Load network weights and layout from file
 * @param filename Name of the file to load from
 * @return 0 if successful
 */
int Network::load(std::string filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cout << "File could not be opened!" << std::endl;
        return 1;
    }

    size_t layerCount = 0;
    if (!(file >> layerCount) || layerCount < 2) {
        std::cout << "Invalid network file!" << std::endl;
        return 1;
    }

    std::vector<std::pair<int,int>> readSizes(layerCount);
    for (size_t i = 0; i < layerCount; i++) {
        if (!(file >> readSizes[i].first >> readSizes[i].second)) {
            std::cout << "Invalid layer header!" << std::endl;
            return 1;
        }
    }

    // Rebuild neuronLayers to match loaded topology
    for (std::vector<Neuron*> &layer : neuronLayers) {
        for (Neuron* neuron : layer) {
            delete neuron;
        }
    }
    neuronLayers.clear();
    sizes = readSizes;
    numLayers = static_cast<int>(readSizes.size());

    for (size_t i = 0; i < readSizes.size(); i++) {
        std::vector<Neuron*> layer;
        for (int j = 0; j < readSizes[i].first; j++) {
            layer.push_back(new Neuron(0.0f, Neuron::NEURON, readSizes[i].second));
        }
        if (i < readSizes.size() - 1) {
            layer.push_back(new Neuron(1.0f, Neuron::BIAS, Neuron::SIGMOID));
        }
        neuronLayers.push_back(layer);
    }

    for (size_t i = 1; i < neuronLayers.size(); i++) {
        size_t expectedWeights = neuronLayers[i - 1].size();
        for (size_t j = 0; j < neuronLayers[i].size(); j++) {
            if (neuronLayers[i][j]->getType() == Neuron::BIAS) {
                continue;
            }
            std::vector<float> &weights = neuronLayers[i][j]->getWeights();
            std::vector<float> &oldChanges = neuronLayers[i][j]->getPreviousChangesToWeights();
            weights.resize(expectedWeights);
            oldChanges.assign(expectedWeights, 0.0f);
            for (size_t k = 0; k < expectedWeights; k++) {
                if (!(file >> weights[k])) {
                    std::cout << "Invalid weight data!" << std::endl;
                    return 1;
                }
            }
        }
    }
    return 0;
}

/**
 * As for use as API in cnn networks
 * Only backpropagates once
 * @param t_trainingData pair of training data. The first @code{std::vector<float>} contains network inputs while the second contains ideal outputs
 * @param t_learningRate learning rate to apply to network
 * @param t_momentum momentum to apply to network
 * @return vector containing deltas of neurons
 */
std::vector<float> Network::train_once(std::pair<std::vector<float>, std::vector<float>> &t_trainingData, float t_learningRate, float t_momentum){
    learningRate = t_learningRate;
    momentum = t_momentum;
    //returned deltas of input layer
    std::vector<float> deltas;

    //TODO improve performance of forward propagation
    //also set activations
    std::vector<Neuron*> networkOutputs = feedForward(t_trainingData.first);
    /*for (size_t i = 0; i < neuronLayers[0].size(); i++) {
        if(neuronLayers[0][i]->getType() == Neuron::NEURON)
            neuronLayers[0][i]->setActivation(t_trainingData.first[i]);
    }*/

    //secondly we need to calculate m_delta for each neuron in the network (except input neurons), we are starting from behind
    //WARNING: changed to calculate input neurons as well after implementation into CNN
    for (int i = neuronLayers.size() - 1; i >= 0; i--) {
        for (size_t j = 0; j < neuronLayers[i].size(); j++) {
            Neuron* neuronToChange = neuronLayers[i][j];
            if (neuronToChange->getType() == Neuron::BIAS) {
                continue;
            }
            //the output layer uses a different function
            if (i == neuronLayers.size() - 1) {
                calculateError(neuronToChange, t_trainingData.second[j]);
            }
            else {
                float sum = 0;
                for (size_t k = 0; k < neuronLayers[i+1].size(); k++) {
                    if(neuronLayers[i + 1][k]->getType() == Neuron::NEURON){
                        sum += neuronLayers[i+1][k]->getDelta() * neuronLayers[i+1][k]->getWeights()[j];
                    }
                }
                if(i == 0){
                    // Return raw upstream gradient dE/dx for callers like CNN ActivationLayer
                    neuronToChange->setDelta(sum);
                    deltas.push_back(sum);
                } else {
                    //m_delta = f'(m_sum)*m_sum(prevDeltas*weights)
                    neuronToChange->setDelta(neuronToChange->actPrime(neuronToChange->getSum()) * sum);
                }
            }
        }
    }

    //we now can calculate the weights
    for (size_t i = 1; i < neuronLayers.size(); i++) {
        for (size_t j = 0; j < neuronLayers[i].size(); j++) {
            Neuron* neuronToChange = neuronLayers[i][j];
            if (neuronToChange->getType() == Neuron::BIAS) {
                continue;
            }
            std::vector<float> &weights = neuronToChange->getWeights();
            std::vector<float> &oldChanges = neuronToChange->getPreviousChangesToWeights();
            for (size_t k = 0; k < neuronLayers[i - 1].size(); k++) {
                float change = backPropMomentum(neuronToChange->getDelta(), neuronLayers[i - 1][k]->getActivation(), oldChanges[k]);
                oldChanges[k] = change;
                weights[k] += change;
            }
        }
    }

    calcRMSE(t_trainingData,networkOutputs);

    return deltas;
 }

float Network::getLearningRate() const {
    return learningRate;
}

void Network::setLearningRate(float learningRate) {
    Network::learningRate = learningRate;
}

float Network::getMomentum() const {
    return momentum;
}

void Network::setMomentum(float momentum) {
    Network::momentum = momentum;
}

int Network::getEpochsToTrain() const {
    return epochsToTrain;
}

void Network::setEpochsToTrain(int epochsToTrain) {
    Network::epochsToTrain = epochsToTrain;
}

int Network::getCurrentEpoch() const {
    return currentEpoch;
}

void Network::setCurrentEpoch(int currentEpoch) {
    Network::currentEpoch = currentEpoch;
}
