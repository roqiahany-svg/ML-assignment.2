from tensorflow.keras.datasets import mnist
import numpy as np
def load_data():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    print("training images:", x_train.shape)
    print("training labels:", y_train.shape)
    print("testing images:", x_test.shape)
    print("testing labels:", y_test.shape)
    print("first image label:", y_train[0])
    return x_train, y_train, x_test, y_test

x_train, y_train, x_test, y_test = load_data()

def preprocess_data(x_train, x_test):
    x_train = x_train / 255.0
    x_test = x_test / 255.0
    x_train = x_train.reshape(-1, 784)
    x_test = x_test.reshape(-1, 784)
    return x_train, x_test

x_train, x_test = preprocess_data(x_train, x_test)
print("training shape after preprocessing:", x_train.shape)
print("testing shape after preprocessing:", x_test.shape)



def split_data(x_train, y_train):
    np.random.seed(42)
    indices = np.random.permutation(len(x_train))
    x_train = x_train[indices]
    y_train = y_train[indices]
    split = int(0.8 * len(x_train))
    x_val = x_train[split:]
    y_val = y_train[split:]
    x_train = x_train[:split]
    y_train = y_train[:split]
    return x_train, y_train, x_val, y_val

x_train, y_train, x_val, y_val = split_data(x_train, y_train)
print("Training data:", x_train.shape)
print("Training labels:", y_train.shape)
print("Validation data:", x_val.shape)
print("Validation labels:", y_val.shape)
print("Testing data:", x_test.shape)
print("Testing labels:", y_test.shape)


def one_hot_encode(y):
    encoded = np.zeros((len(y), 10))
    for i in range(len(y)):
        encoded[i][y[i]] = 1
    return encoded

y_train_encoded = one_hot_encode(y_train)
y_val_encoded = one_hot_encode(y_val)
y_test_encoded = one_hot_encode(y_test)
print("Training labels:", y_train_encoded.shape)
print("Validation labels:", y_val_encoded.shape)
print("Testing labels:", y_test_encoded.shape)

def initialize_parameters(layersizes,activation):
    weights = []
    biases = []
    for i in range(len(layersizes)-1):
        n_in=layersizes[i]
        n_out=layersizes[i+1]
        if activation.lower()=="relu"and i<len(layersizes)-2:
            w=np.random.randn(n_in,n_out)*np.sqrt(2/n_in)
        else:
            w=np.random.randn(n_in,n_out)*np.sqrt(2/(n_in+n_out))

        b=np.zeros((1,n_out))
        weights.append(w)
        biases.append(b)
    return weights, biases


def sigmoid(z):
    return 1/(1+np.exp(-z))

def relu(z):
    return np.maximum(0,z)

def sigmoid_derivative(z):
    s=sigmoid(z)
    return s*(1-s)

def relu_derivative(z):
    return (z>0).astype(float)

def forward(x, weights, biases, activation):
    Zvalues=[]
    Avalues=[x]
    A=x
    number_of_layers=len(weights)
    for i in range(number_of_layers):
        Z=np.dot(A,weights[i])+biases[i]
        Zvalues.append(Z)
        if i<number_of_layers-1:
            if activation.lower()=="sigmoid":
                A=sigmoid(Z)
            elif activation.lower()=="relu":
                A=relu(Z)
        else:
            A=Z
        Avalues.append(A)
    cache={"Z":Zvalues,"A":Avalues}
    return A,cache


def softmax(z):
    exp_z=np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z/np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy(y_true, y_pred):
    y_pred=np.clip(y_pred, 1e-12, 1-1e-12)
    loss=-np.sum(y_true*np.log(y_pred), axis=1)
    return np.mean(loss)


def output_error(y_pred, y_true):
    return y_pred-y_true


def output_gradients(cache, dZ):
    A_prev=cache["A"][-2]
    m=A_prev.shape[0]
    dW=A_prev.T @ dZ/m
    db=np.sum(dZ, axis=0, keepdims=True)/m
    return dW, db

def hidden_backward(dZ_next, W_next, Z_current, activation):

    dA_current = dZ_next @ W_next.T

    if activation.lower() == "relu":
        derivative = relu_derivative(Z_current)

    elif activation.lower() == "sigmoid":
        derivative = sigmoid_derivative(Z_current)

    else:
        raise ValueError("Unsupported activation")

    dZ_current = dA_current * derivative

    return dZ_current


def hidden_gradients(weights, cache, dZ_out, activation):

    L = len(weights)

    dZ = [None] * L
    dW = [None] * L
    db = [None] * L

    dZ[-1] = dZ_out

    for l in reversed(range(L - 1)):

        dZ[l] = hidden_backward(
            dZ[l + 1],
            weights[l + 1],
            cache["Z"][l],
            activation
        )

        m = cache["A"][l].shape[0]

        dW[l] = cache["A"][l].T @ dZ[l] / m

        db[l] = np.sum(dZ[l], axis=0, keepdims=True) / m

    return dW, db




def evaluate(x, y, weights, biases, activation):
    logits,cache=forward(x, weights, biases, activation)
    y_pred=softmax(logits)
    predictions= np.argmax(y_pred, axis=1)
    accuracy= np.mean(predictions== y)
    return accuracy


def predict(x, weights, biases, activation):
    logits, cache = forward(x, weights, biases, activation)
    y_pred = softmax(logits)
    prediction = np.argmax(y_pred, axis=1)
    return prediction[0]



def create_mini_batches(x, y, batch_size):

    indices = np.random.permutation(len(x))

    x_shuffled = x[indices]
    y_shuffled = y[indices]

    mini_batches = []

    for i in range(0, len(x), batch_size):

        x_batch = x_shuffled[i:i + batch_size]
        y_batch = y_shuffled[i:i + batch_size]

        mini_batches.append((x_batch, y_batch))

    return mini_batches



def update_parameters(weights, biases, dW, db, learning_rate):

    for i in range(len(weights)):

        weights[i] -= learning_rate * dW[i]

        biases[i] -= learning_rate * db[i]

    return weights, biases



def train(x_train, y_train, x_val, y_val,weights, biases, activation,epochs, batch_size, learning_rate):
    
    for epoch in range(epochs):

  
        mini_batches = create_mini_batches(
            x_train, y_train, batch_size
        )

        total_loss = 0


        for x_batch, y_batch in mini_batches:

    
            logits, cache = forward(
                x_batch, weights, biases, activation
            )

     
            y_pred = softmax(logits)
            loss = cross_entropy(y_batch, y_pred)

            total_loss += loss * len(x_batch)

 
            dZ_out = output_error(y_pred, y_batch)

            dW, db = hidden_gradients(
                weights, cache, dZ_out, activation
            )

            dW_out, db_out = output_gradients(
                cache, dZ_out
            )

            dW[-1] = dW_out
            db[-1] = db_out

      
            weights, biases = update_parameters(
                weights, biases, dW, db, learning_rate
            )

  
        train_loss = total_loss / len(x_train)

   
        val_logits, val_cache = forward(
            x_val, weights, biases, activation
        )

        val_pred = softmax(val_logits)
        val_loss = cross_entropy(y_val, val_pred)

        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Training Loss: {train_loss:.4f} "
            f"- Validation Loss: {val_loss:.4f}"
        )

    return weights, biases


def gradient_check(x, y, weights, biases, activation,
                   epsilon=1e-7, num_checks=3):


    logits, cache = forward(x, weights, biases, activation)
    y_pred = softmax(logits)

    dZ_out = output_error(y_pred, y)

    dW, db = hidden_gradients(
        weights, cache, dZ_out, activation
    )

    dW_out, db_out = output_gradients(cache, dZ_out)

    dW[-1] = dW_out
    db[-1] = db_out


    def calculate_loss():
        logits, _ = forward(x, weights, biases, activation)
        y_pred = softmax(logits)
        return cross_entropy(y, y_pred)

    errors = []


    parameters = [
        ("Weights", weights, dW),
        ("Biases", biases, db)
    ]

    for name, params, grads in parameters:
        for layer in range(len(params)):

            param = params[layer]

            indices = np.linspace(
                0, param.size - 1,
                min(num_checks, param.size),
                dtype=int
            )

            for flat_index in indices:

                index = np.unravel_index(flat_index, param.shape)

                original_value = param[index]

       
                param[index] = original_value + epsilon
                loss_plus = calculate_loss()

                param[index] = original_value - epsilon
                loss_minus = calculate_loss()


                param[index] = original_value

         
                numerical_gradient = (
                    loss_plus - loss_minus
                ) / (2 * epsilon)


                analytical_gradient = grads[layer][index]

  
                relative_error = abs(
                    numerical_gradient - analytical_gradient
                ) / max(
                    1e-8,
                    abs(numerical_gradient) + abs(analytical_gradient)
                )

                errors.append(relative_error)

        print(
            name,
            "maximum relative error:",
            max(errors)
        )


    max_error = max(errors)

    if max_error < 1e-5:
        print("Gradient Check Passed!")
        return True
    else:
        print("Gradient Check Failed!")
        return False



def main():
    x_train, y_train, x_test, y_test=load_data()
    x_train, x_test=preprocess_data(x_train, x_test)
    
    x_train, y_train, x_val, y_val = split_data(x_train, y_train)

    y_train_encoded= one_hot_encode(y_train)
    y_val_encoded= one_hot_encode(y_val)

    num_hidden_layers= int(input("number of hidden layers: "))

    hidden_sizes=[]

    for i in range(num_hidden_layers):
        neurons= int(input("number of neurons in hidden layer "+ str(i + 1) + ": "))
        hidden_sizes.append(neurons)

    activation=input("choose activation (sigmoid/relu): ").lower()

    while activation!="sigmoid" and activation!="relu":
        activation= input("invalid, write sigmoid or relu: ").lower()

    layersizes=[784]+hidden_sizes+[10]

    print("network architecture:", layersizes)

    weights,biases=initialize_parameters(layersizes, activation)
    gradient_check(
    x_train[:5],
    y_train_encoded[:5],
    weights,
    biases,
    activation
)
    
    epochs = 10
    batch_size = 64
    learning_rate = 0.01

    weights,biases=train(x_train, y_train_encoded,x_val, y_val_encoded,weights, biases, activation,epochs, batch_size, learning_rate)

    val_accuracy=evaluate(x_val, y_val, weights, biases, activation)
    test_accuracy=evaluate(x_test, y_test, weights, biases, activation)

    print("validation accuracy:", val_accuracy)
    print("test accuracy:", test_accuracy)

    index = int(input("enter a test image index (0-9999): "))

    prediction = predict(x_test[index:index + 1],weights, biases, activation)

    print("Predicted digit:", prediction)
    print("Actual digit:", y_test[index])


if __name__ == "__main__":
    main()
