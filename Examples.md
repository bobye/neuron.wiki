### Running Examples

run [UFLDL Sparse AutoEncoder exercise](http://ufldl.stanford.edu/wiki/index.php/Exercise:Sparse_Autoencoder) in parallel. It should take about 12 seconds on my PC:) 

	sbt 'run-main neuron.tutorials.ImageAutoEncoderTest'
	cd data/UFLDL/sparseae/
	matlab -r "display_sparseae.m"

 ![UFLDL SAE](https://raw.githubusercontent.com/bobye/neuron/master/data/UFLDL/sparseae/results25.png)
