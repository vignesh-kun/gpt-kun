import torch
from torch import nn
batchsize = 30
def examples(count):
    inputs = torch.rand((count, 2)) * 10
    input_x, input_y = inputs[:,0], inputs[:,1]
    outputs = (input_x + input_y).unsqueeze(1)
    return inputs, outputs

input_train, output_train = examples(1000)
input_val, output_val = examples(1000)

model = nn.Sequential(
    nn.Linear(2,4),
    nn.Linear(4,1)
)

optimizer = torch.optim.SGD(model.parameters(), lr = 0.001)

for epoch in range(0,500):
    for start in range(0, len(input_train), batchsize):
        end = start + batchsize
        inputs = input_train[start: end]
        expected_ouputs = output_train[start: end]
        actual_output = model(inputs)

        loss = torch.nn.functional.mse_loss(actual_output, expected_ouputs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if(epoch %10 ==0):
        with torch.no_grad():
            outputs = model(input_val)
            expected_ouputs = output_val
            loss = torch.nn.functional.mse_loss(outputs, expected_ouputs)
            print(f"Loss in {epoch}: ",loss)


print(model(torch.ones(1,2)))