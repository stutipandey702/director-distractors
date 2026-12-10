from __future__ import print_function
from __future__ import division

import sys
import os
import argparse
import subprocess
import random
import time
import pdb
import itertools
import yaml
import numpy as np
import copy
from datetime import datetime

import run_names

def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')

parser = argparse.ArgumentParser()
# saving
parser.add_argument('result_directory', default = None, help='Directory to write results to.')
parser.add_argument('--project_name', type = str, default = '')
parser.add_argument('--config', type = str, required = True)
parser.add_argument('--use_gpu', type = str2bool, default = False)
# parser.add_argument('--wandb_use', type = str2bool, default = True)
# parser.add_argument('--wandb_mode', type = str, default = 'offline')
# parser.add_argument('--logdir', type = str, default = '~/logdir/$(date +%Y%m%d-%H%M%S)/')
parser.add_argument('--logdir', type = str, default = 'results/')

#python embodied/agents/director/train.py --logdir ~/logdir/$(date +%Y%m%d-%H%M%S) --configs hallway --task hallway_four

# common setup
parser.add_argument('--env_name', type = str, required = True)
parser.add_argument('--task', type = str, required = True) # env task name

# variables
parser.add_argument('--num_trials', default = 1, type=int, help='The number of trials to launch.')
parser.add_argument('--condor', default = False, action='store_true', help='run experiments on condor')
parser.add_argument('--distractors_per_room', type=int, default=0)
parser.add_argument('--env_alpha', type=float, default=None,
                    help='Video/diamonds blend: fraction of the env image kept '
                         '(0 = full distractor, 1 = env only). Required for '
                         'video and diamonds tasks, ignored otherwise.')
parser.add_argument('--wandb', type = str2bool, default = True,
                    help='Stream live metrics to wandb from each job.')
parser.add_argument('--wandb_project', type = str, default = 'director-distractors')
parser.add_argument('--seg_scale', type=int, default=None,
                    help='DMC distractor mask resolution (default from config: 4). '
                         '1 reproduces the original, pre-fix mask.')
parser.add_argument('--seed_start', type=int, default=1,
                    help='First seed; runs seeds seed_start .. seed_start+num_trials-1.')
parser.add_argument('--variation_name', type=str, default=None,
                    help='Override the var name used in run names / wandb group '
                         '(e.g. to add seeds to an existing group).')


FLAGS = parser.parse_args()
USES_ALPHA = any(k in FLAGS.task for k in ('video', 'diamonds', 'color'))
if USES_ALPHA and FLAGS.env_alpha is None:
    parser.error(f'--env_alpha is required for {FLAGS.task} (e.g. --env_alpha 0.7)')
if not USES_ALPHA:
    FLAGS.env_alpha = None  # not used by this task; don't put it in the config

ct = 0
EXECUTABLE = 'exp.sh'
WANDB_KEY_FILE = os.path.expanduser('~/.wandb_api_key')
BAD_MACHINES = ['gpu4002.chtc.wisc.edu', 'gpu2008.chtc.wisc.edu']


def ensure_wandb_key_file():
    """Write just the wandb API key (from $WANDB_API_KEY or ~/.netrc) to a
    user-only file that condor transfers to each job; exp.sh exports it.
    Keeps the key out of the submit file / job ad and out of the repo."""
    key = os.environ.get('WANDB_API_KEY')
    if not key:
        import netrc
        try:
            auth = netrc.netrc().authenticators('api.wandb.ai')
        except (FileNotFoundError, netrc.NetrcParseError):
            auth = None
        key = auth[2] if auth else None
    if not key:
        sys.exit('No wandb API key found: run `wandb login` or pass --wandb false')
    fd = os.open(WANDB_KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(key.strip())
    os.chmod(WANDB_KEY_FILE, 0o600)

def run_trial(outfile, cmd):

    if FLAGS.condor:
        submitFile = 'universe = container\n'
        submitFile += 'executable = ' + EXECUTABLE + "\n"
        submitFile += 'arguments = ' + cmd + '\n'
        submitFile += 'batch_name = %s\n' % outfile  # shown by condor_q
        submitFile += 'error = %s.err\n' % outfile
        submitFile += 'log = %s.log\n' % outfile
        submitFile += 'output = %s.out\n' % outfile
        submitFile += 'stream_output = true\n'
        submitFile += 'stream_error  = true\n'
        # submitFile += 'error =  /dev/null\n'
        # submitFile += 'log = /dev/null\n'
        # submitFile += 'output = /dev/null\n'
        submitFile += 'should_transfer_files = YES\n'
        submitFile += 'when_to_transfer_output = ON_EXIT\n'
        submitFile += 'transfer_output_files = results/%s.zip\n' % outfile
        # submitFile += 'transfer_output_remaps = "%s.zip = osdf:///chtc/staging/p/<user>/%s.zip"\n' % (outfile, outfile)
        submitFile += 'container_image = docker://brahmasp1/director:latest6\n'

        # squid
        setup_files = ''  # e.g. 'file:///staging/p/<user>/env.tar.gz'
        # staging
        common_main_files = """exp.sh, embodied, dataset """
        if FLAGS.wandb:
            common_main_files += ', ' + WANDB_KEY_FILE

        submitFile += 'transfer_input_files = {}, {}\n'.format(setup_files, common_main_files)
        # GPU nodes where TensorFlow could not initialise the GPU: jobs crash within
        # seconds there and condor keeps sending the next queued job to them.
        bad = ' && '.join('(Machine =!= "{}")'.format(m) for m in BAD_MACHINES)
        submitFile += 'requirements = (OpSysMajorVer > 7) && (HasCHTCStaging == true) && {}\n'.format(bad)
        if FLAGS.use_gpu:
            submitFile += '+WantGPULab = true\n'
            submitFile += '+WantGPUDriver = true\n'
            submitFile += '+GPUJobLength = "long"\n'
            submitFile += 'request_gpus = 1\n'
            submitFile += 'require_gpus = (Capability >= 8.0 && Capability < 9.0)\n'
            submitFile += 'gpus_minimum_memory = 20000M\n'
        submitFile += 'request_cpus = 2\n'
        submitFile += 'request_memory = 48GB\n'
        submitFile += 'request_disk = 100GB\n'
        submitFile += 'queue'

        # with open('sample_submit.sub', 'w') as samp_sub:
        #     samp_sub.write(submitFile)
        proc = subprocess.Popen('condor_submit', stdin=subprocess.PIPE)
        proc.stdin.write(submitFile.encode())
        proc.stdin.close()
        time.sleep(0.25)
    else:
        # TODO
        pdb.set_trace()
        #subprocess.run('"conda init bash; conda activate research; {}"'.format(cmd), shell=True)
        #cmd = 'bash -c "source activate root"' 
        subprocess.Popen(('conda run -n research ' + cmd).split())

def get_cmd(var_cfg):

    arguments = ''
    for key in var_cfg.keys():
        if key != 'algo' and key != 'env_name':
            arguments += '--{} {} '.format(key, var_cfg[key])
 
    if 'algo' in var_cfg:
        arguments += '--configs {} {}'.format(FLAGS.env_name, var_cfg['algo'])
    else:
        arguments += '--configs {}'.format(FLAGS.env_name)
    print (arguments)
    if FLAGS.condor:
        cmd = '%s' % (arguments)
    return cmd

def _launch_trial(seeds, exp_name, algo, variation_name, variation_cfg):

    # variation_cfg['wandb.use'] = FLAGS.wandb_use
    # variation_cfg['wandb.project'] = exp_name + '-' + FLAGS.env_name + '-' + FLAGS.task
    # variation_cfg['wandb.mode'] = FLAGS.wandb_mode
    # variation_cfg['wandb.group'] = algo
    variation_cfg['task'] = FLAGS.task

    global ct
    timestamp = datetime.now().strftime('%Y%m%d')

    # <METHOD>_<DOMAIN>_<DISTRACTOR>_<SEED> (see run_names.py) for the study's
    # projects; other projects keep the old <env>_<task>_..._<date> naming.
    named = exp_name in run_names.METHODS
    for seed in seeds:
        if named:
            outfile = run_names.run(exp_name, FLAGS.task, seed, FLAGS.env_alpha)
            group = run_names.group(exp_name, FLAGS.task, FLAGS.env_alpha)
        else:
            outfile = '{}_{}_{}_{}_{}_{}_{}'\
                .format(FLAGS.env_name, FLAGS.task, exp_name, algo, variation_name, seed, timestamp)
            group = '{}_{}_{}_{}_{}'.format(
                FLAGS.env_name, FLAGS.task, exp_name, algo, variation_name)

        if os.path.exists(outfile):
            continue
        variation_cfg['logdir'] = FLAGS.logdir + outfile
        variation_cfg['distractors_per_room'] = FLAGS.distractors_per_room
        if FLAGS.env_alpha is not None:
            variation_cfg['env_alpha'] = FLAGS.env_alpha
        variation_cfg['seed'] = seed
        if FLAGS.seg_scale is not None:
            variation_cfg['env.seg_scale'] = FLAGS.seg_scale
        variation_cfg['wandb.use'] = FLAGS.wandb
        if FLAGS.wandb:
            variation_cfg['wandb.project'] = FLAGS.wandb_project
            variation_cfg['wandb.group'] = group
            variation_cfg['wandb.name'] = outfile
        # variation_cfg['wandb.run_name'] = 'seed_{}'.format(seed)
        # variation_cfg['wandb.id'] = outfile
        cmd = get_cmd(variation_cfg)
        run_trial(outfile, cmd)
        ct += 1
        print ('submitted job number: %d' % ct)

def _get_hp_combs(all_hps):
    hp_config = all_hps
    hp_names = sorted(hp_config.keys())
    all_hp_lists = []
    for hname in hp_names:
        all_hp_lists.append(hp_config[hname])
    all_combs = list(itertools.product(*all_hp_lists))
    return all_combs, hp_names

def main():  # noqa
    if FLAGS.result_directory is None:
        print('Need to provide result directory')
        sys.exit()

    if FLAGS.wandb and FLAGS.condor:
        ensure_wandb_key_file()

    #seeds = [random.randint(0, 1e6) for _ in range(FLAGS.num_trials)]
    seeds = [FLAGS.seed_start + i for i in range(FLAGS.num_trials)]

    with open(f'{FLAGS.config}', 'r') as file:
        config = yaml.safe_load(file)

    include = set([FLAGS.project_name])
    cfg_keys = []
    for exp_name in config.keys():
        if exp_name in include:
            cfg_keys.append(exp_name)

    print ('getting results for {}'.format(cfg_keys))
    for exp_name in cfg_keys:
        directory = FLAGS.result_directory + '_' + FLAGS.env_name + '_' + exp_name
        if not os.path.exists(directory):
            os.makedirs(directory)
        common = config[exp_name]['common']
        common_hps = common['hps'] if 'hps' in common else {}
        algorithms = config[exp_name]['algorithms']
        
        for algo in algorithms:
            # get base config of algo
            algo_cfg = copy.deepcopy(algorithms[algo])
            # get algorithm specific hps
            algo_hps = copy.deepcopy(algo_cfg['hps']) if 'hps' in algo_cfg else {}
            # include common configs
            algo_cfg.update(common)
            if 'hps' in algo_cfg:
                del algo_cfg['hps'] # delete after accessing it

            # combine algo specific and common hps
            all_hps = copy.deepcopy(common_hps)
            all_hps.update(algo_hps)

            if len(all_hps):
                all_combs, hp_names = _get_hp_combs(all_hps)
                for idx, comb in enumerate(all_combs):
                    var_name = f'var{idx}'
                    for hidx, hname in enumerate(hp_names):
                        algo_cfg[hname] = comb[hidx]
                    _launch_trial(seeds, exp_name, algo, var_name, algo_cfg)
            else:
                # Video/diamonds runs are named by their blend alpha (var0.7_1, var0.2_1)
                # so different alphas get distinct outfiles and wandb groups.
                if USES_ALPHA:
                    var_name = f'var{FLAGS.env_alpha:g}_1'
                else:
                    var_name = 'var0'
                if FLAGS.variation_name:
                    var_name = FLAGS.variation_name
                _launch_trial(seeds, exp_name, algo, var_name, algo_cfg)

    print('%d experiments ran.' % ct)

if __name__ == "__main__":
    main()

