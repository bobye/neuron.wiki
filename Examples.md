### Running Examples

- run [UFLDL Sparse AutoEncoder exercise](http://ufldl.stanford.edu/wiki/index.php/Exercise:Sparse_Autoencoder) in parallel. It should take about 12 seconds on my PC:) 
```
sbt 'run-main neuron.examples.ImageAutoEncoderTest'
```
<img src="https://raw.githubusercontent.com/bobye/neuron/master/data/UFLDL/sparseae/results25.png" alt="UFLDL SAE" width=250 />


- run Multi-layer Perceptron on [MNIST](http://yann.lecun.com/exdb/mnist/) and [MNIST Variations](http://www.iro.umontreal.ca/~lisa/twiki/bin/view.cgi/Public/MnistVariations)
```
sbt 'run-main neuron.examples.MLP_MNIST basic train std t10k'
```