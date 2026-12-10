"""
extract_tb_images.py — extract image summaries from TensorBoard event files
and save them as PNGs, then optionally delete the event files.

Usage:
  python extract_tb_images.py --logdir /staging/p/$USER/pinpad_fall-26
  python extract_tb_images.py --logdir /staging/p/$USER/pinpad_fall-26 --delete
  python extract_tb_images.py --logdir /staging/p/$USER/pinpad_fall-26 --out ~/images
  python extract_tb_images.py --logdir /staging/p/$USER/pinpad_fall-26 --workers 8

Saves at most one image per IMAGE_EVERY steps (bucket-based), so exact step
values don't matter — works even when steps are like 10001, 20001, etc.
The final image for each tag is always saved as well.

Output layout:
  <out_dir>/<run_name>/step_<step>_<tag>.png
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
import os
import sys
from pathlib import Path

IMAGE_EVERY = 2_500_000   # one image saved per this many env steps


KEEP_TAGS = {
    'report/task_subgoal_image',
    'episode/policy_image_with_goal',
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--logdir', required=True, help='Root directory to search for event files')
    p.add_argument('--out', default='./extracted_images', help='Output directory for images')
    p.add_argument('--delete', action='store_true', help='Delete event files after extraction')
    p.add_argument('--workers', type=int, default=1,
                   help='Number of event files to process in parallel (default: 1)')
    p.add_argument('--skip-existing', action='store_true',
                   help='Skip experiments whose output folder already exists')
    return p.parse_args()


def extract_images_from_event_file(event_path, out_dir):
    try:
        import tensorflow as tf
        events = tf.compat.v1.train.summary_iterator(str(event_path))
    except ImportError:
        try:
            from tensorboard.backend.event_processing import event_file_loader
        except ImportError:
            sys.exit("Need tensorflow or tensorboard installed: pip install tensorboard")
        events = event_file_loader.EventFileLoader(str(event_path)).Load()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_images = 0
    # Per-tag bucket tracking: save at most one image per IMAGE_EVERY steps per tag
    last_saved_bucket = {}
    # Per-tag most recent image seen, so the final image is always saved even
    # when it falls into an already-filled bucket
    last_seen = {}
    last_saved_step = {}

    def save(step, tag, b):
        fname = out_dir / f'step_{step:08d}_{tag}.png'
        with open(fname, 'wb') as f:
            f.write(b)

    try:
        for event in events:
            step = event.step
            bucket = step // IMAGE_EVERY

            for value in event.summary.value:
                raw_tag = value.tag
                if raw_tag not in KEEP_TAGS:
                    continue
                tag = raw_tag.replace('/', '_').replace(' ', '_')

                img_bytes = None

                if value.HasField('image'):
                    img_bytes = [value.image.encoded_image_string]
                elif value.HasField('tensor'):
                    tensor = value.tensor
                    if tensor.dtype == 7:  # DT_STRING
                        img_bytes = list(tensor.string_val)

                if not img_bytes:
                    continue
                # Only save the last env's image (index -1) to avoid duplicates
                b = img_bytes[-1]
                last_seen[raw_tag] = (step, tag, b)

                if bucket <= last_saved_bucket.get(raw_tag, -1):
                    continue  # already saved an image from this bucket for this tag

                save(step, tag, b)
                n_images += 1
                last_saved_bucket[raw_tag] = bucket
                last_saved_step[raw_tag] = step

    except Exception as e:
        print(f'  Warning: error reading {event_path}: {e}')

    for raw_tag, (step, tag, b) in last_seen.items():
        if last_saved_step.get(raw_tag) != step:
            save(step, tag, b)
            n_images += 1

    return n_images


def process_event_file(event_path, out_root):
    run_name = event_path.parent.name
    out_dir = out_root / run_name
    print(f'\nProcessing: {event_path}')
    print(f'  -> saving images to {out_dir}')
    n_images = extract_images_from_event_file(event_path, out_dir)
    return event_path, n_images


def main():
    args = parse_args()
    logdir = Path(args.logdir)
    out_root = Path(args.out)

    event_files = list(logdir.rglob('events.out.tfevents.*'))
    print(f'Found {len(event_files)} event files under {logdir}')
    print(f'Saving one image per {IMAGE_EVERY:,} steps per tag')

    if args.skip_existing:
        new_event_files = []
        skipped = 0
        for event_path in event_files:
            if (out_root / event_path.parent.name).is_dir():
                print(f'Skipping existing output folder: {out_root / event_path.parent.name}')
                skipped += 1
            else:
                new_event_files.append(event_path)
        event_files = new_event_files
        print(f'Skipped {skipped} existing experiments; processing {len(event_files)} new experiments')

    if not event_files:
        print('Nothing to process.')
        return

    if args.workers < 1:
        sys.exit('--workers must be at least 1')

    total_images = 0
    deleted = []

    if args.workers == 1:
        results = (process_event_file(p, out_root) for p in event_files)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(process_event_file, event_files, repeat(out_root))

    for event_path, n in results:
        print(f'  -> extracted {n} images')
        total_images += n

        if args.delete:
            event_path.unlink()
            deleted.append(event_path)
            print(f'  -> deleted {event_path.name}')

    print(f'\nDone. Extracted {total_images} images total.')
    if deleted:
        print(f'Deleted {len(deleted)} event files.')
    print(f'Images saved to: {out_root}')


if __name__ == '__main__':
    main()