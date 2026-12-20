# Introduction

This repository contains an implementation of a decoder-only transformer written with pure [JAX](https://docs.jax.dev/en/latest/beginner_guide.html). Overall, it contains from-scratch implementations of:

- Embedding Tables
- Linear Layers
- Dropout
- Self Attention
- Layer Normalization
- Cross Entropy Loss
- AdamW
- And other mechanisms like residual connections and batching

I trained it on the script of Star Wars: A New Hope which can be found [here](https://imsdb.com/scripts/Star-Wars-A-New-Hope.html), below are the training and validation losses over 5000 epochs. Not that crazy of overfitting happening but it would help if I lowered the depth of the model slightly (dropout proportions are already quite high at 0.5)

```
epoch: 1, train loss: 5.206369400024414, valid loss: 5.929643154144287
epoch: 500, train loss: 2.503925323486328, valid loss: 2.5942466259002686
epoch: 1000, train loss: 2.1767849922180176, valid loss: 2.224170684814453
epoch: 1500, train loss: 1.942286729812622, valid loss: 2.019535541534424
epoch: 2000, train loss: 1.7589770555496216, valid loss: 1.9215694665908813
epoch: 2500, train loss: 1.6262555122375488, valid loss: 1.8278104066848755
epoch: 3000, train loss: 1.5031872987747192, valid loss: 1.7707442045211792
epoch: 3500, train loss: 1.4446702003479004, valid loss: 1.694467544555664
epoch: 4000, train loss: 1.3871564865112305, valid loss: 1.6405123472213745
epoch: 4500, train loss: 1.3048592805862427, valid loss: 1.6047505140304565
epoch: 5000, train loss: 1.249172568321228, valid loss: 1.5904321670532227
```

And here is some of the fine literature that the model produced

```
GOLD LEADER
Standing by.

INT. GOLD FIVE'S Y-WING - COCKPIT

GOLD LEADER
Stay do in the speel fighter.

GOLD LEADER
(over headset)
Gold Five.

RED LEADER
I can, think you have to computer in
through the Death Star surface.

INT. RED LEADER'S COCKPIT

Red Ten looks view at looks at the pirateship and hit fighter.
```

## Acknowledgements

Through this project, there were many resources that I found useful, they include the book [Deep Learning with JAX](https://www.manning.com/books/deep-learning-with-jax) by Grigory Sapunov, the lecture [Let's build GPT: from scratch, in code, spelled out](https://youtu.be/kCc8FmEb1nY?si=eZ-Zn_DwNlOeXwZw) by Andrej Karpathy and of course, the [Attention Is All You Need](https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf) Paper.

## Disclaimer

Though it is a transformer implementation, I did not implement checkpointing and model saving, so you would have to take my word for it when I say it works on my machine, if you intend to run the training script and aren't afraid of losing minutes of training progress due to a randomly thrown error.

## Running

### On CPU/locally

Install [Python](https://www.python.org/downloads/) (>=3.15) and [uv](https://docs.astral.sh/uv/getting-started/installation/) (>=0.13.9).

Clone this repository in the working directory of your choice using:

```bash
git clone https://github.com/jundaemon/jax_lm.git
```

Pick a dataset you want to train on (ideally 1 to 10 MB in size), name it `data.txt` and put it in the root of this repository's working directory, then run

```bash
uv run src/train.py
```

### On a Google Cloud TPU

This is what I did, I trained it on a Google Cloud VM running a TPU v6e and it took roughly 10 minutes, inclusive of training and token generation. To do this, first install [Google Cloud CLI](https://docs.cloud.google.com/sdk/docs/install-sdk).

Then authenticate and setup your configuration using

```bash
gcloud init
```

Create a project using

```bash
gcloud projects create name_of_your_choice
gcloud config set project name_you_set
```

Enable the TPU API for your project (note that to do this, you would need to setup billing for the project in the Google Cloud console)

```bash
gcloud services enable tpu.googleapis.com
```

Create a VM using

```bash
export TPU_NAME="tpu_name_of_your_choice"
export ZONE="zone_of_your_choice"

gcloud compute tpus tpu-vm create $TPU_NAME \
  --zone=$ZONE \
  --accelerator-type=v6e-1 \
  --version=v2-alpha-tpuv6e \
  --spot
```

Once all of that is done, you can SSH into the VM using

```bash
gcloud compute tpus tpu-vm ssh $TPU_NAME --zone=$ZONE
```

In the VM, install uv and clone the repository. Now exit the VM and copy your desired training data into the VM using

```bash
gcloud compute tpus tpu-vm scp /path/to/local_file $TPU_NAME:~/destination_path --zone=$ZONE
```

Once the training data is in the root of the cloned repository, SSH back into the VM and you can finally run

```bash
uv run src/train.py
```
