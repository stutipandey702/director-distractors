"""List all unique image summary tags in TensorBoard event files."""
import sys
from pathlib import Path

def main():
    logdir = Path(sys.argv[1])
    event_files = list(logdir.rglob('events.out.tfevents.*'))
    print(f'Found {len(event_files)} event file(s)')

    try:
        import tensorflow as tf
        def get_events(p):
            return tf.compat.v1.train.summary_iterator(str(p))
    except ImportError:
        from tensorboard.backend.event_processing import event_file_loader
        def get_events(p):
            return event_file_loader.EventFileLoader(str(p)).Load()

    tags = set()
    for ef in event_files:
        print(f'Scanning {ef.name} ...')
        try:
            for event in get_events(ef):
                for value in event.summary.value:
                    if value.HasField('image') or (value.HasField('tensor') and value.tensor.dtype == 7):
                        tags.add(value.tag)
        except Exception as e:
            print(f'  Warning: {e}')

    print('\nImage tags found:')
    for t in sorted(tags):
        print(f'  {t}')

if __name__ == '__main__':
    main()