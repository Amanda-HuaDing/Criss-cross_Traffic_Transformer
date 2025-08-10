# CTT

This repository contains the official implementation of:

**Time Will Tell: Criss-cross Transformer for Encrypted Traffic Analysis**

This work is currently under review for publication in *IEEE Transactions on Services Computing*.

---

### Overview

<img src="figure/Overview.png" width="100%">

We present a novel algorithm, **Criss-cross Traffic Transformer (CTT)**, designed to address the unique challenges of encrypted traffic analysis.

CTT offers a unified framework capable of accommodating various analytical granularities, including packet-level, flow-level, and packet-to-flow level. Beyond encrypted traffic classification, CTT also extends to encrypted traffic forecasting.

---

### Project Structure

```
CTT/
├── README.md                 # Project documentation and setup instructions
├── main.py                   # Main entry point for training and testing the model
├── figure/                   # Figures and visualizations for the paper
├── layers/                   # Core neural network layer implementations
│   ├── CTT_backbone.py      # Main CTT architecture with cross-attention mechanisms
│   ├── CTT_layers.py        # Custom layer implementations (positional encoding, etc.)
│   ├── RevIN.py             # Reversible Instance Normalization layer
│   └── Embed.py             # Embedding layers for temporal and positional encoding
├── models/                   # Model definitions and configurations
│   └── CTT.py               # CTT model wrapper and configuration management
├── utils/                    # Utility functions and helper modules
│   ├── timefeatures.py      # Time feature extraction and encoding utilities
│   ├── tools.py             # General utility functions for data processing
│   ├── metrics.py           # Evaluation metrics and performance calculations
│   └── masking.py           # Attention masking utilities
├── data_provider/            # Data loading and preprocessing modules
│   ├── data_loader.py       # Dataset classes for different traffic analysis levels
│   └── data_factory.py      # Data factory for creating appropriate data loaders
└── exp/                     # Experiment management and execution
    ├── exp_main.py          # Main experiment execution logic
    └── exp_basic.py         # Basic experiment configuration and setup
```
---

### SetUp

```shell
conda create -n CTT python=3.8
source activate CTT
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116
pip install scipy==1.8.1
pip install scikit-learn
pip install matplotlib
```
---

### Data 

1. Download the datasets

You will need raw network traffic data in PCAP format.

- [ISCX-VPN2016](https://www.unb.ca/cic/datasets/vpn.html)

- [ISCX-Tor2016](https://www.unb.ca/cic/datasets/tor.html)

- [USTC-TSC2016](https://github.com/davidyslu/USTC-TFC2016) 
- [CIC-IoT2022](https://www.unb.ca/cic/datasets/iotdataset-2022.html#:~:text=This%20project%20aims%20to%20generate,%2Dbased%20and%20Z%2DWave) 
- [CSTNet-TLS1.3](https://drive.google.com/drive/folders/1BUo5TMRuXNvTqNYy0RLeHk4l4Q3BuzSk)

2. Data Preparation

Use [Tranalyzer2](https://tranalyzer.com/downloads) to preprocess PCAP files and convert network traffic into multivariate time series.

Flow-level processing:
```shell
$ t2caplist directory > pcap_list.txt
$ tranalyzer -R pcap_list.txt -w out 
```

Packet-level processing:
```shell
$ t2caplist directory > pcap_list.txt
$ tranalyzer -R pcap_list.txt -s -w out 
```

For more detailed instructions, refer to the official [Tranalyzer2 documentation](https://tranalyzer.com/download/doc/documentation.pdf).

### Train 
#### Encrypted traffic classification
- Flow-level (ISCX-VPN2016)
```shell
python -u main.py --data=ISCX-VPN2016 --mode=analysis --level=flow 
```
- Packet-level (ISCX-VPN2016)
```shell
python -u main.py --data=ISCX-VPN2016 --mode=analysis --level=packet
```
- Packet-to-flow level (ISCX-VPN2016)
```shell
python -u main.py --data=ISCX-VPN2016 --mode=analysis --level=packet2flow
```
#### Encrypted traffic forecasting
- Flow-level (ISCX-VPN2016)
```shell
python -u main.py --data=ISCX-VPN2016 --mode=pred --level=flow
```

