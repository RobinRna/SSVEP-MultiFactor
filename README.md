# SSVEP-MultiFactor

Code repository for the study:

**Multi-Factor Stimulus Effects Across Decoding Algorithms in SSVEP-Based BCI**

This repository provides method-level implementations corresponding to the preprocessing, decoding, model-training, and evaluation procedures used in the study.

## Methods

### Correlation-based decoders

- CCA [1]
- RCCA [2]
- FBCCA [3]
- TRCA [4]

### Conventional supervised methods

- SVM [5], [6]
- RF [7]

### Neural-network methods

- EEGNet [8]
- DDGCNN [9]
- CNN [10], [11]
- CNN+Mixup [10]–[12]
- SE-CNN [10], [13], [14]
- SE-CNN+Mixup [10], [12]–[14]
- CNN-Former-T1 [15], [16]
- CNN-Former-T1+Mixup [12], [15], [16]
- CNN-Former-T2 [15], [16]
- CNN-Former-T2+Mixup [12], [15], [16]

CNN-Former-T1 and CNN-Former-T2 use one and two Transformer encoder layers respectively. DDGCNN follows the architecture described in [9]; the repository retains the study-specific input and evaluation interface.

## Dataset

The EEG dataset is hosted separately from this code repository:

**[Multi-Factor SSVEP EEG Dataset](https://dx.doi.org/10.21227/j9tc-5091)**

The dataset contains EEG recordings from 15 participants under 18 stimulus conditions defined by combinations of colour, shape, and spacing ratio.

The four SSVEP target frequencies are:

- 10.25 Hz
- 11.25 Hz
- 12.25 Hz
- 13.25 Hz

The primary decoding analyses use the following six EEG channels:

`O1, O2, P3, P4, T5, T6`

Please refer to the dataset repository and the study materials for the complete experimental protocol and data organisation.

## Code

`EEG_PREPROCESSING.py` contains the core raw-block trial extraction, EEG quality-control, and interpolation procedures. The decoder files contain method-specific signal representations, model definitions, fold-level training or fitting functions, trial-level score aggregation, and evaluation metrics.

For window-based decoding, each 6 s stimulation segment is divided into six consecutive, non-overlapping 1 s windows. Each window produces a four-class score vector, and the six score vectors from the same trial are averaged to obtain one trial-level prediction.

## Environment

Software versions and model-specific training settings are reported in the Supplementary Materials.

## References

[1] Z. Lin, C. Zhang, W. Wu, and X. Gao, “Frequency recognition based on canonical correlation analysis for SSVEP-based BCIs,” *IEEE Trans. Biomed. Eng.*, vol. 53, no. 12, pp. 2610–2614, Dec. 2006, doi: 10.1109/TBME.2006.886577.

[2] H. D. Vinod, “Canonical ridge and econometrics of joint production,” *J. Econometrics*, vol. 4, no. 2, pp. 147–166, 1976, doi: 10.1016/0304-4076(76)90010-5.

[3] X. Chen, Y. Wang, S. Gao, T.-P. Jung, and X. Gao, “Filter bank canonical correlation analysis for implementing a high-speed SSVEP-based brain–computer interface,” *J. Neural Eng.*, vol. 12, no. 4, Art. no. 046008, 2015, doi: 10.1088/1741-2560/12/4/046008.

[4] M. Nakanishi, Y. Wang, X. Chen, Y.-T. Wang, X. Gao, and T.-P. Jung, “Enhancing detection of SSVEPs for a high-speed brain speller using task-related component analysis,” *IEEE Trans. Biomed. Eng.*, vol. 65, no. 1, pp. 104–112, Jan. 2018, doi: 10.1109/TBME.2017.2694818.

[5] C. J. C. Burges, “A tutorial on support vector machines for pattern recognition,” *Data Min. Knowl. Discov.*, vol. 2, no. 2, pp. 121–167, 1998, doi: 10.1023/A:1009715923555.

[6] I. Martišius and R. Damaševičius, “A prototype SSVEP based real time BCI gaming system,” *Comput. Intell. Neurosci.*, vol. 2016, Art. no. 3861425, 2016, doi: 10.1155/2016/3861425.

[7] L. Breiman, “Random forests,” *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001, doi: 10.1023/A:1010933404324.

[8] V. J. Lawhern, A. J. Solon, N. R. Waytowich, S. M. Gordon, C. P. Hung, and B. J. Lance, “EEGNet: A compact convolutional neural network for EEG-based brain–computer interfaces,” *J. Neural Eng.*, vol. 15, no. 5, Art. no. 056013, 2018, doi: 10.1088/1741-2552/aace8c.

[9] S. Zhang, D. An, J. Liu, J. Chen, Y. Wei, and F. Sun, “Dynamic decomposition graph convolutional neural network for SSVEP-based brain–computer interface,” *Neural Netw.*, vol. 172, Art. no. 106075, 2024, doi: 10.1016/j.neunet.2023.12.029.

[10] A. Ravi, N. H. Beni, J. Manuel, and N. Jiang, “Comparing user-dependent and user-independent training of CNN for SSVEP BCI,” *J. Neural Eng.*, vol. 17, no. 2, Art. no. 026028, 2020, doi: 10.1088/1741-2552/ab6a67.

[11] N. K. N. Aznan, S. Bonner, J. D. Connolly, N. Al Moubayed, and T. P. Breckon, “On the classification of SSVEP-based dry-EEG signals via convolutional neural networks,” in *Proc. IEEE Int. Conf. Syst., Man, Cybern. (SMC)*, Miyazaki, Japan, 2018, pp. 3726–3731, doi: 10.1109/SMC.2018.00631.

[12] H. Zhang, M. Cisse, Y. N. Dauphin, and D. Lopez-Paz, “mixup: Beyond empirical risk minimization,” in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2018.

[13] J. Hu, L. Shen, and G. Sun, “Squeeze-and-excitation networks,” in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Salt Lake City, UT, USA, 2018, pp. 7132–7141, doi: 10.1109/CVPR.2018.00745.

[14] H. Liu, “Brain-computer music interface system based on SSVEP,” M.S. thesis, Sch. Comput. Inf. Technol., Beijing Jiaotong Univ., Beijing, China, 2023, doi: 10.26944/d.cnki.gbfju.2023.000571.

[15] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, “Attention is all you need,” in *Adv. Neural Inf. Process. Syst.*, vol. 30, Long Beach, CA, USA, 2017, pp. 5998–6008.

[16] J. Yue, X. Xiao, K. Wang, W. Yi, T.-P. Jung, M. Xu, and D. Ming, “Augmenting electroencephalogram transformer for steady-state visually evoked potential-based brain–computer interfaces,” *Cyborg Bionic Syst.*, vol. 6, Art. no. 0379, 2025, doi: 10.34133/cbsystems.0379.

## License

This repository is released under the MIT License.
