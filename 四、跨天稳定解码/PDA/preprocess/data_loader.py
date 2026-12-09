from sklearn.utils import shuffle
import numpy as np

def monkey_spike_transform(day_spike, day_cursor, window_size):
    trial_num = len(day_spike)

    time_segment_list, pos_label_list = [], []
    for tr_idx in range(trial_num):
        trial_spike, trial_cursor = day_spike[tr_idx], day_cursor[tr_idx]
        time_sample = []
        label_sample = trial_cursor[(window_size -1):(trial_spike.shape[0]), :]
        label_sample = np.array(label_sample).astype(np.float32)
        for time_idx in range(window_size -1, trial_spike.shape[0]):
            a = trial_spike[(time_idx - window_size + 1):(time_idx+1), :]
            time_sample.append(a)

        time_sample = np.array(time_sample).astype(np.float32)
        time_segment_list.append(time_sample)
        pos_label_list.append(label_sample)

    return time_segment_list, pos_label_list

def monkey_cursor_transform(day_cursor, day_target_idx, window_size, time_delay=5):
    trial_num = len(day_cursor)

    cursor_segment_list, target_idx_segment_list = [], []
    for tr_idx in range(trial_num):
        trial_cursor, trial_dir_idx = day_cursor[tr_idx], day_target_idx[tr_idx]
        cursor_sample = []
        target_idx_sample = []
        # target_idx_sample = np.zeros(shape=(trial_cursor.shape[0]-window_size+1, dir_size))
        # target_idx_sample[:, trial_dir_idx] = np.ones(target_idx_sample.shape[0])
        # time_delay = 4
        for time_idx in range(window_size-1, trial_cursor.shape[0]-time_delay):
            a = trial_cursor[(time_idx - window_size + 1):(time_idx+1), :]
            cursor_sample.append(a)

            # target_idx_sample.append(trial_cursor[time_idx+1, :])
            target_idx_sample.append(trial_dir_idx[time_idx+time_delay, :])

        cursor_sample = np.array(cursor_sample).astype(np.float32)
        cursor_segment_list.append(cursor_sample)

        target_idx_sample = np.array(target_idx_sample).astype(np.float32)
        target_idx_segment_list.append(target_idx_sample)

    return cursor_segment_list, target_idx_segment_list

def format_monkey_spike_from_trial(time_segment_list, pos_label_list):
    trial_num = len(time_segment_list)
    time_segment_format, pos_label_format = time_segment_list[0], pos_label_list[0]
    for i in range(1, trial_num):
        time_segment_format = np.concatenate((time_segment_format, time_segment_list[i]), axis=0)
        pos_label_format = np.concatenate((pos_label_format, pos_label_list[i]), axis=0)

    return time_segment_format, pos_label_format

def get_monkey_spike_size(day_spike, day_cursor, window_size, is_pos=False):
    if not is_pos:
        time_segment_list, pos_label_list = monkey_spike_transform(day_spike, day_cursor, window_size)
    else:
        time_segment_list, pos_label_list = monkey_cursor_transform(day_spike, day_cursor, window_size)
    time_segment_format, pos_label_format = format_monkey_spike_from_trial(time_segment_list, pos_label_list)
    return pos_label_format.shape[0]

def get_all_input_spike(day_spike, day_cursor, window_size, is_shuffle=False, is_pos=False):
    if not is_pos:
        time_segment_list, pos_label_list = monkey_spike_transform(day_spike, day_cursor, window_size)
    else:
        time_segment_list, pos_label_list = monkey_cursor_transform(day_spike, day_cursor, window_size)
    time_segment_format, pos_label_format = format_monkey_spike_from_trial(time_segment_list, pos_label_list)

    if is_shuffle:
        time_segment_format, pos_label_format = shuffle(time_segment_format, pos_label_format)

    return time_segment_format, pos_label_format

def monkey_spike_generator(day_spike, day_cursor, window_size, batch_size, is_shuffle=False, is_pos=False):
    time_segment_format, pos_label_format = get_all_input_spike(day_spike, day_cursor, window_size, is_shuffle, is_pos)

    batch_count = 0
    while True:
        if batch_size * batch_count >= time_segment_format.shape[0]:
            if is_shuffle:
                time_segment_format, pos_label_format = shuffle(time_segment_format, pos_label_format)
            batch_count = 0

        start_index = batch_count * batch_size
        end_index = min(start_index + batch_size, time_segment_format.shape[0])
        batch_feature = time_segment_format[start_index: end_index]

        batch_label = pos_label_format[start_index: end_index]
        batch_length = np.array(end_index - start_index)
        batch_count += 1

        # return a iterator
        yield batch_feature, batch_label, batch_length
