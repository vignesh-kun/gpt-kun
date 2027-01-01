#aim: to make data of sum (1-10)
#perfect values for now : lr = 0.0001, batch size = 20,epoch(0,700), %100loss
#perfect values for now : lr = 0.00002, batch size = 20,epoch(0,700), %100loss

import torch
from torch import nn

def create_data(count):
    input = torch.rand((count, 2)) *10

    input_x = input[:,0]
    input_y = input[:,1]
    output = (input_x+input_y).unsqueeze(1)

    return input, output

trained_input, trained_output = create_data(1000)
validation_input, validation_output = create_data(1000)

#print(trained_input, trained_output, validation_input, validation_output)
#above we created basically data sets
#----------------------------------------------------------------------------

#now we move onto neural network to create thinking ai
neural_network = nn.Sequential(
    nn.Linear(2,4),
    nn.Linear(4,1)
)

#now we write optimizer : takes weights,biases, -> after verf, adjusts them using SGD(schoctiatic gradient descent)
optimizer = torch.optim.SGD(
    neural_network.parameters(), #basically giving them each nn.linear access
    lr = 0.00002 #how much of bigh jump, no overshoot
)
''' parameter random values checking of wights,bias #SGD
for name, parameter in neural_network.named_parameters():
    print(name)
    print(parameter)
'''

batchsize = 20


for epoch in range(0,700):
    for start in range(0, len(trained_input), batchsize):
        end = start+batchsize
        batch_input = trained_input[start:end]
        batch_output = trained_output[start:end]

        prediction_batch_output = neural_network(batch_input)
        # ^ forward pass - this is called

        #Loss: prediciton - batch_output
        loss = nn.functional.mse_loss(
            prediction_batch_output, batch_output
        )
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if epoch % 100 == 0:
        with torch.no_grad():
            outputs = neural_network(validation_input)
            loss = nn.functional.mse_loss(
                outputs, validation_output
            )

        print(epoch, "loss: ",loss.item())


#test
test_inputs = torch.tensor([
    [1.0, 1.0],
    [5.0, 3.0],
    [7.0, 2.0],
    [9.0, 9.0]
])

with torch.no_grad():
    test_output = neural_network(test_inputs)

print(test_output)