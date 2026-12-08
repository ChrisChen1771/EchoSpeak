from neural_family import NeuralFamily

def load(folder):
    recognizer=NeuralFamily(folder/'neural_family.pt')
    return lambda bb,image,direction: recognizer.predict_projections(image,direction)
