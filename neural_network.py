import math
import random
import os
os.system('cls')

def reLu(x):
    return x if x>0 else 0

def reLu_prime(x):
    return 1 if x>0 else 0

def sigmoid(x):
    return 1/(1+math.exp(-x))

def sigmoid_prime(x):
    s = sigmoid(x)
    return s*(1-s)

def identity(x): return x

def identity_prime(x): return 1

class Neuron_Layer:
    def __init__(self,is_biased = True):
        self.neuron_grad_values = []
        self.neuron_pre_activation_vals = []
        self.neuron_post_activation_vals = []
        self.neuron_activations = []
        self.neuron_activations_prime = []
        self.neuron_error = []
        self.weights:list[list[float]] = []
        self.is_biased = is_biased

        #init default neuron
        if is_biased:
            self.add_neuron(identity,identity_prime,1,is_biased)

    def add_neuron(self,activation=identity,activation_prime=identity_prime,value = 1, is_bias = False):
        """Defalut Neuron with no specified functions is a nuetral neuron"""
        #A neuron is its value, and activations
        self.neuron_grad_values.append(0)
        self.neuron_pre_activation_vals.append(value)
        self.neuron_error.append(0)
        #A neutral neuron has an initial value of 1
        if is_bias:
            self.neuron_post_activation_vals.append(1)
        else:
            self.neuron_post_activation_vals.append(0)

        self.neuron_activations.append(activation)
        self.neuron_activations_prime.append(activation_prime)

    def pop_neuron(self):
        self.neuron_grad_values.pop()
        self.neuron_pre_activation_vals.pop()
        self.neuron_post_activation_vals.pop()
        self.neuron_activations.pop()
        self.neuron_error.pop()
        self.neuron_activations_prime.pop()

    def apply_activations(self):
        """Applies the activation function to all neurons in this layer"""
        for i in range(1,len(self.neuron_grad_values)):
            self.neuron_post_activation_vals[i] = self.neuron_activations[i](self.neuron_pre_activation_vals[i])
    def activation_as_identity(self):
        """Makes the activation to be equal to the pre-activation"""
        for i in range(1,len(self.neuron_grad_values)):
            self.neuron_post_activation_vals[i] = self.neuron_pre_activation_vals[i]

    def apply_activations_prime(self):
        """Applies the derivative of the activation function to all neurons in this layer"""
        for i in range(1,len(self.neuron_grad_values)):
            self.neuron_grad_values[i] *= self.neuron_activations_prime[i](self.neuron_pre_activation_vals[i])

    def get_num_neurons(self):
        return len(self.neuron_grad_values)

    def set_error(self, exp_output):
        start = 0
        if self.is_biased:
            start = 1

        for i in range(start,self.get_num_neurons()):
            self.neuron_error[i] = exp_output[i-start] - self.neuron_post_activation_vals[i]

    def get_error(self,layer):
        #layer = self #delete this line after you're done

        nxt_start = 0
        if layer.is_biased:
            nxt_start = 1

        start = 1 if self.is_biased else 0

        for curr_neuron in range(start,self.get_num_neurons()):
            my_sum = 0
            for next_neuron in range(nxt_start,layer.get_num_neurons()):
                my_sum += layer.neuron_error[next_neuron] * self.weights[next_neuron-nxt_start][curr_neuron]
                                                    
            self.neuron_error[curr_neuron] = my_sum * self.neuron_activations_prime[curr_neuron](self.neuron_pre_activation_vals[curr_neuron])
            
    

    
    def normalize(self,max_magnitude):
        start = 1 if self.is_biased else 0
        for i in range(start,self.get_num_neurons()):
            self.neuron_post_activation_vals[i] /= max_magnitude


    def __str__(self):
        representation = ''
        for neuron_value in self.neuron_grad_values:
            representation += f'{neuron_value} \n\n'
        return representation

class Neural_network:
    def __init__(self):
        self.layers:list[Neuron_Layer] = []

    def add_neuron(self,layer_num,activation=identity,activation_prime=identity_prime,value = 1):
        """Defalut Neuron with no specified functions is a nuetral neuron"""

        #case 1 adding to existing layer
        if len(self.layers) > layer_num:
            self.layers[layer_num].add_neuron(activation,activation_prime,value)

        #case 2 adding to a new layer
        else:
            #check if the new layer_num will be subsequent to the current latest layer_num
            if len(self.layers) != layer_num:
                raise ValueError('Invalid layer_num, layer number must be <= the number of layers')
            my_layer = Neuron_Layer()
            my_layer.add_neuron(activation,activation_prime,value)
            self.layers.append(my_layer)

        #Fix the weights
        if len(self.layers) < 2:
            return
        
        #update the weights for the previous layer
        if layer_num > 0:
            self.layers[layer_num-1].weights.append([])
            
            #for each neuron from prev_layer, give it its weight
            for _ in range(self.layers[layer_num-1].get_num_neurons()):
                self.layers[layer_num-1].weights[-1].append(random.random()*0.02-0.01)

        #update the weights for the layer in question
        if layer_num < len(self.layers)-1:
            for nxt_neuron in range(self.layers[layer_num+1].get_num_neurons()):
                self.layers[layer_num].weights[nxt_neuron].append(random.random()*0.02-0.01)

    def forward_prop(self,input=[]):
        if not len(input) == self.layers[0].get_num_neurons()-1:
            raise BufferError("Invalid input size")
        #set the post activation vals for the input layer
        start = 0
        if self.layers[0].is_biased:
            start = 1
        
        for i in range(start,self.layers[0].get_num_neurons()):
            self.layers[0].neuron_post_activation_vals[i] = input[i-start]

        for layer_num in range(len(self.layers)-1):
            #all layes except for output layers use their weighted sum
            start = 1
            if not self.layers[layer_num+1].is_biased:
                start = 0
            #for each neuron in the next layer except for biased neuron
            for neuron_num in range(start,self.layers[layer_num+1].get_num_neurons()):
                #get weighted sum (z)
                weighted_sum = 0

                for curr_neuron_num in range(self.layers[layer_num].get_num_neurons()):
                    weighted_sum += (self.layers[layer_num].neuron_post_activation_vals[curr_neuron_num] *
                                    self.layers[layer_num].weights[neuron_num-start][curr_neuron_num])
                #set the pre-activations values
                self.layers[layer_num+1].neuron_pre_activation_vals[neuron_num] = weighted_sum

            #then apply activations
            if layer_num+1 < len(self.layers)-1:
                self.layers[layer_num+1].apply_activations()
            else:
                self.layers[layer_num+1].activation_as_identity()
        #check invalidity
        for final_val in self.layers[-1].neuron_post_activation_vals:
            if math.isnan(final_val):
                raise ValueError("The output is not a number")

        if self.layers[-1].is_biased:
            return [final_val for final_val in self.layers[-1].neuron_post_activation_vals][1:]
        return [final_val for final_val in self.layers[-1].neuron_post_activation_vals]

    def backward_prop(self, my_input,expected_output, learn_rate = 0.1):
        self.forward_prop(my_input)
        self.layers[-1].set_error(expected_output)

        for i in range(len(self.layers)-2,-1,-1):
            #get the layers error for each neuron
            self.layers[i].get_error(self.layers[i+1])
            
        for i in range(len(self.layers)-1):
            #get the new updated weights
            nxt_start = 1 if self.layers[i+1].is_biased else 0
            start = 1 if self.layers[i].is_biased else 0

            for neuron in range(start,self.layers[i].get_num_neurons()):
                for nxt_neuron in range(nxt_start,self.layers[i+1].get_num_neurons()):
                    self.layers[i].weights[nxt_neuron-nxt_start][neuron] += (learn_rate*
                                                                             self.layers[i+1].neuron_error[nxt_neuron]*
                                                                             self.layers[i].neuron_post_activation_vals[neuron])

    def __str__(self):
        representation = ''
        for layer in self.layers:
            for i in range(len(layer.weights)):
                representation += '|'
                for j in range(len(layer.weights[0])):
                    representation += f' {layer.weights[i][j]} '
                representation += '|\n'
            representation += '--\n'
        return representation
    
    def train(self,data:list[(list[float],list[float])],limit:int,learn_rate = 0.1):

        for i in range(limit):
            total_loss = 0
            for my_input, my_output in data:
                self.backward_prop(my_input, my_output, learn_rate)
                pred = self.forward_prop(my_input)
                total_loss += sum((pred[j]-my_output[j])**2 for j in range(len(my_output)))
            step = int(limit/2)-1

            continue
            #debugging step
            if i % step == 0:
                print(f'Epoch {i}, loss: {total_loss}')

                sample = round(random.random()*len(data)-1)
                x,y = data[sample]
                pred_output = self.forward_prop(x)
                print(f'Predicted {pred_output} from input: {x}, ::: True output: {y}\n')

    def print_self(self):
        for layer in range(len(self.layers)):
            print(f'Layer number {layer}')
            for neuron in range(self.layers[layer].get_num_neurons()):
                print(f'N:{neuron}: err:{self.layers[layer].neuron_error[neuron]} pre_act:{self.layers[layer].neuron_pre_activation_vals[neuron]} act:{self.layers[layer].neuron_post_activation_vals[neuron]}',end='   ')
            print('\n\n')

    def get_total_error(self):
        sum = 0
        for i in range(len(self.layers[-1].get_num_neurons())):
            sum += abs(self.layers[-1].neuron_error[i])**2
        return math.sqrt(sum)

data = [
    ([i],[i+1]) for i in range(100)
]

def teach_network(data:list[(list[float],list[float])]):
    """Returns a network with the highest accuracy to predict the given data"""
    eg_x, eg_y = data[round(random.random()*len(data)-1)]
    input_size = len(eg_x)
    output_size = len(eg_y)

    func_list = [identity,reLu,sigmoid]
    func_prime_list = [identity_prime,reLu_prime,sigmoid_prime]

    my_network = Neural_network()
    for network_no in range(10):
        new_network = Neural_network()
        #init input layer
        for i in range(input_size):
            new_network.add_neuron(0,identity,identity_prime,0)
        
        #build the hidden layer randomly
        for layer in range(5):
            if random.random()<0.5: continue
            curr_layer = len(new_network.layers)
            for neurons in range(5):
                if random.random()<0.5: continue
                func_no = round(random.random()*len(func_list)-1)
                new_network.add_neuron(curr_layer,func_list[func_no],func_prime_list[func_no],0)

        #finish up with the output layer
        layer_num = len(new_network.layers)
        for i in range(output_size):
            new_network.add_neuron(layer_num,identity,identity_prime,0)

        #train the network
        try:
            if network_no == 0:
                my_network = new_network
            new_network.train(data,1000,0.01)
            new_network.forward_prop(eg_x)
            
            if my_network.get_total_error() > new_network.get_total_error():
                my_network = new_network

        except Exception as e:
            print(f'failed: {e}')

    return my_network
    
my_net = teach_network(data)
entry_no = round(random.random()*len(data)-1)
x,y = data[entry_no]
pred_y = my_net.forward_prop(x)
print(f'From input {x}, we expect output {y}. But we got {pred_y}')