import numpy as np

def create_sequences(spike_data, kin_data, bins_before):
    spike_seq = []
    kin_seq = []
    
    for i in range(bins_before, len(spike_data)):
        # 溯源下标：回溯过去 bins_before 个点
        spike_seq.append(spike_data[i - bins_before : i + 1])
        kin_seq.append(kin_data[i])
        
    return np.array(spike_seq, dtype=np.float32), np.array(kin_seq, dtype=np.float32)