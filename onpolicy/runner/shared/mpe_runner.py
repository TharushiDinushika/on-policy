import time
import numpy as np
import torch
from onpolicy.runner.shared.base_runner import Runner
import wandb
import imageio

def _t2n(x):
    return x.detach().cpu().numpy()

def compute_coverage_rate(obs_batch, num_agents, num_landmarks, coverage_threshold=0.1):
    lm_start = 4
    n_threads = obs_batch.shape[0]
    per_thread_coverage = []

    if num_landmarks == 0:
        return 0.0

    for t in range(n_threads):
        covered = 0
        for lm in range(num_landmarks):
            lm_x_idx = lm_start + lm * 2
            lm_y_idx = lm_start + lm * 2 + 1
            for agent_id in range(num_agents):
                obs = obs_batch[t, agent_id]
                if lm_y_idx >= len(obs):
                    break
                rel_x = obs[lm_x_idx]
                rel_y = obs[lm_y_idx]
                dist  = np.sqrt(rel_x ** 2 + rel_y ** 2)
                if dist < coverage_threshold:
                    covered += 1
                    break
        per_thread_coverage.append(covered / num_landmarks)

    return float(np.mean(per_thread_coverage))

def compute_reward_metrics(reward_history):
    arr = np.array(reward_history)
    return {
        "mean":  float(np.mean(arr)),
        "std":   float(np.std(arr)),
        "min":   float(np.min(arr)),
        "max":   float(np.max(arr)),
    }

def steps_to_convergence(reward_log, threshold=0.9, smooth_window=10):
    if len(reward_log) < smooth_window:
        return len(reward_log)
    arr     = np.array(reward_log)
    kernel  = np.ones(smooth_window) / smooth_window
    smooth  = np.convolve(arr, kernel, mode='valid')
    peak    = smooth.max()
    target  = threshold * peak
    hits    = np.where(smooth >= target)[0]
    return int(hits[0]) if len(hits) > 0 else len(reward_log)

class MPERunner(Runner):
    """Runner class to perform training, evaluation. and data collection for the MPEs. See parent class for details."""
    def __init__(self, config):
        super(MPERunner, self).__init__(config)
        self._episode_reward_history = []
        self._episode_coverage_history = []
        self._episode_win_rate_history = []
        self._best_mean_reward = -100000.0

    def run(self):
        self.warmup()   

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            for step in range(self.episode_length):
                # Sample actions
                values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env = self.collect(step)
                    
                # Obser reward and next obs
                obs, rewards, dones, infos = self.envs.step(actions_env)

                data = obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic

                # insert data into buffer
                self.insert(data)

            # compute return and update network
            self.compute()
            train_infos = self.train()
            
            # post process
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads
            
            # save model
            if (episode % self.save_interval == 0 or episode == episodes - 1):
                self.save()

            # log information
            if episode % self.log_interval == 0:
                end = time.time()
                print("\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n"
                        .format(self.all_args.scenario_name,
                                self.algorithm_name,
                                self.experiment_name,
                                episode,
                                episodes,
                                total_num_steps,
                                self.num_env_steps,
                                int(total_num_steps / (end - start))))

                if self.env_name == "MPE":
                    env_infos = {}
                    for agent_id in range(self.num_agents):
                        idv_rews = []
                        for info in infos:
                            if 'individual_reward' in info[agent_id].keys():
                                idv_rews.append(info[agent_id]['individual_reward'])
                        agent_k = 'agent%i/individual_rewards' % agent_id
                        env_infos[agent_k] = idv_rews

                    # compute average coverage rate over the entire episode
                    obs_batch = self.buffer.obs[:-1].reshape(-1, self.num_agents, self.buffer.obs.shape[-1])
                    num_landmarks = getattr(self.all_args, "num_landmarks", self.num_agents)
                    coverage = compute_coverage_rate(
                        obs_batch,
                        num_agents=self.num_agents,
                        num_landmarks=num_landmarks,
                    )
                    
                    final_obs_batch = self.buffer.obs[-2].reshape(-1, self.num_agents, self.buffer.obs.shape[-1])
                    final_coverage = compute_coverage_rate(
                        final_obs_batch,
                        num_agents=self.num_agents,
                        num_landmarks=num_landmarks,
                    )
                    final_landmarks = final_coverage * num_landmarks

                    train_infos["landmark_coverage_rate"] = coverage
                    train_infos["final_covered_landmarks"] = final_landmarks
                    print("  [eval] coverage rate: {:.3f}  final landmarks: {:.2f}".format(coverage, final_landmarks))

                train_infos["average_episode_rewards"] = np.mean(self.buffer.rewards) * self.episode_length
                mean_ep_rew = train_infos["average_episode_rewards"]
                self._episode_reward_history.append(float(mean_ep_rew))
                self._episode_coverage_history.append(float(coverage) if 'coverage' in locals() else 0.0)
                if mean_ep_rew > self._best_mean_reward:
                    self._best_mean_reward = mean_ep_rew

                if self.all_args.scenario_name == "simple_tag_adapt":
                    win_rates = []
                    for count, info in enumerate(infos):
                        if 'is_success' in infos[count][0].keys():
                            win_rates.append(1 if infos[count][0]['is_success'] else 0)
                    
                    win_rate_str = ""
                    if len(win_rates) > 0:
                        win_rate = np.mean(win_rates)
                        self._episode_win_rate_history.append(win_rate)
                        win_rate_str = f"  win rate: {win_rate:.3f}"
                        if type(train_infos) == list:
                            train_infos[0]["win_rate"] = win_rate
                        else:
                            train_infos["win_rate"] = win_rate
                    print(f"  [train] mean ep reward: {mean_ep_rew:.3f}{win_rate_str}")
                else:
                    print(f"  [train] mean ep reward: {mean_ep_rew:.3f}")
                self.log_train(train_infos, total_num_steps)
                self.log_env(env_infos, total_num_steps)

            # eval
            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

        self._print_convergence_summary()

    def _print_convergence_summary(self):
        if not self._episode_reward_history:
            return

        conv_ep = steps_to_convergence(self._episode_reward_history)
        stats   = compute_reward_metrics(self._episode_reward_history)
        jump    = float(np.mean(self._episode_reward_history[:10])) \
                  if len(self._episode_reward_history) >= 10 \
                  else float(np.mean(self._episode_reward_history))
        peak_cov = float(np.max(self._episode_coverage_history)) \
                   if self._episode_coverage_history else 0.0
        mean_cov = float(np.mean(self._episode_coverage_history)) \
                   if self._episode_coverage_history else 0.0

        print("\n" + "=" * 60)
        print("  TRAINING SUMMARY")
        print("=" * 60)
        print(f"  Peak reward          : {stats['max']:.3f}")
        std_err = stats['std'] / np.sqrt(max(1, len(self._episode_reward_history)))
        print(f"  Mean reward (all)    : {stats['mean']:.3f} ± {std_err:.3f}")
        print(f"  Jump-start reward    : {jump:.3f}  (first 10 episodes)")
        print(f"  Steps to convergence : episode {conv_ep}  (90% of peak)")
        
        if self.all_args.scenario_name == "simple_spread":
            print(f"  Peak coverage rate   : {peak_cov:.3f}")
            print(f"  Mean coverage rate   : {mean_cov:.3f}")
        elif self.all_args.scenario_name == "simple_tag_adapt":
            if getattr(self, '_episode_win_rate_history', None):
                win_rates = np.array(self._episode_win_rate_history) * 100
                win_rate_mean = np.mean(win_rates)
                win_rate_std = np.std(win_rates) / np.sqrt(max(1, len(win_rates)))
                print(f"  Mean win rate        : {win_rate_mean:.2f} ± {win_rate_std:.2f} (%)")
                
        print(f"  Best model saved     : (peak mean reward: {self._best_mean_reward:.3f})")
        print("=" * 60 + "\n")

    def warmup(self):
        # reset env
        obs = self.envs.reset()

        # replay buffer
        if self.use_centralized_V:
            share_obs = obs.reshape(self.n_rollout_threads, -1)
            share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, axis=1)
        else:
            share_obs = obs

        self.buffer.share_obs[0] = share_obs.copy()
        self.buffer.obs[0] = obs.copy()

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()
        value, action, action_log_prob, rnn_states, rnn_states_critic \
            = self.trainer.policy.get_actions(np.concatenate(self.buffer.share_obs[step]),
                            np.concatenate(self.buffer.obs[step]),
                            np.concatenate(self.buffer.rnn_states[step]),
                            np.concatenate(self.buffer.rnn_states_critic[step]),
                            np.concatenate(self.buffer.masks[step]))
        # [self.envs, agents, dim]
        values = np.array(np.split(_t2n(value), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_prob), self.n_rollout_threads))
        rnn_states = np.array(np.split(_t2n(rnn_states), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_states_critic), self.n_rollout_threads))
        # rearrange action
        if self.envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
            for i in range(self.envs.action_space[0].shape):
                uc_actions_env = np.eye(self.envs.action_space[0].high[i] + 1)[actions[:, :, i]]
                if i == 0:
                    actions_env = uc_actions_env
                else:
                    actions_env = np.concatenate((actions_env, uc_actions_env), axis=2)
        elif self.envs.action_space[0].__class__.__name__ == 'Discrete':
            actions_env = np.squeeze(np.eye(self.envs.action_space[0].n)[actions], 2)
        else:
            raise NotImplementedError

        return values, actions, action_log_probs, rnn_states, rnn_states_critic, actions_env

    def insert(self, data):
        obs, rewards, dones, infos, values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[dones == True] = np.zeros(((dones == True).sum(), *self.buffer.rnn_states_critic.shape[3:]), dtype=np.float32)
        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

        if self.use_centralized_V:
            share_obs = obs.reshape(self.n_rollout_threads, -1)
            share_obs = np.expand_dims(share_obs, 1).repeat(self.num_agents, axis=1)
        else:
            share_obs = obs

        self.buffer.insert(share_obs, obs, rnn_states, rnn_states_critic, actions, action_log_probs, values, rewards, masks)

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_episode_rewards = []
        eval_coverage_rates = []
        eval_obs = self.eval_envs.reset()

        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, *self.buffer.rnn_states.shape[2:]), dtype=np.float32)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        for eval_step in range(self.episode_length):
            self.trainer.prep_rollout()
            eval_action, eval_rnn_states = self.trainer.policy.act(np.concatenate(eval_obs),
                                                np.concatenate(eval_rnn_states),
                                                np.concatenate(eval_masks),
                                                deterministic=True)
            eval_actions = np.array(np.split(_t2n(eval_action), self.n_eval_rollout_threads))
            eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))
            
            if self.eval_envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
                for i in range(self.eval_envs.action_space[0].shape):
                    eval_uc_actions_env = np.eye(self.eval_envs.action_space[0].high[i]+1)[eval_actions[:, :, i]]
                    if i == 0:
                        eval_actions_env = eval_uc_actions_env
                    else:
                        eval_actions_env = np.concatenate((eval_actions_env, eval_uc_actions_env), axis=2)
            elif self.eval_envs.action_space[0].__class__.__name__ == 'Discrete':
                eval_actions_env = np.squeeze(np.eye(self.eval_envs.action_space[0].n)[eval_actions], 2)
            else:
                raise NotImplementedError

            # Obser reward and next obs
            eval_obs, eval_rewards, eval_dones, eval_infos = self.eval_envs.step(eval_actions_env)
            eval_episode_rewards.append(eval_rewards)

            cov = compute_coverage_rate(
                eval_obs,
                num_agents=self.num_agents,
                num_landmarks=getattr(self.all_args, "num_landmarks", self.num_agents),
            )
            eval_coverage_rates.append(cov)

            eval_rnn_states[eval_dones == True] = np.zeros(((eval_dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
            eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones == True] = np.zeros(((eval_dones == True).sum(), 1), dtype=np.float32)

        eval_episode_rewards = np.array(eval_episode_rewards)
        eval_env_infos = {}
        eval_env_infos['eval_average_episode_rewards'] = np.sum(np.array(eval_episode_rewards), axis=0)
        eval_average_episode_rewards = np.mean(eval_env_infos['eval_average_episode_rewards'])
        
        if self.all_args.scenario_name == "simple_spread":
            mean_coverage = float(np.mean(eval_coverage_rates))
            num_landmarks = getattr(self.all_args, "num_landmarks", self.num_agents)
            final_landmarks = float(eval_coverage_rates[-2] * num_landmarks) if len(eval_coverage_rates) >= 2 else 0.0
            
            eval_env_infos['eval_landmark_coverage_rate'] = mean_coverage
            eval_env_infos['eval_final_covered_landmarks'] = final_landmarks
            print("eval average episode rewards of agent: " + str(eval_average_episode_rewards) + f"  coverage: {mean_coverage:.3f}  final landmarks: {final_landmarks:.2f}")
        elif self.all_args.scenario_name == "simple_tag_adapt":
            win_rates = []
            for count, info in enumerate(eval_infos):
                if 'is_success' in eval_infos[count][0].keys():
                    win_rates.append(1 if eval_infos[count][0]['is_success'] else 0)
            
            win_rate_str = ""
            if len(win_rates) > 0:
                win_rate_mean = np.mean(win_rates) * 100
                win_rate_std = (np.std(win_rates) * 100) / np.sqrt(max(1, len(win_rates)))
                win_rate_str = f"  win rate: {win_rate_mean:.2f} ± {win_rate_std:.2f} (%)"
                eval_env_infos['eval_win_rate'] = [win_rate_mean]

            print("eval average episode rewards of team: {:.3f}{}".format(eval_average_episode_rewards, win_rate_str))
        else:
            print("eval average episode rewards of team: {:.3f}".format(eval_average_episode_rewards))
        self.log_env(eval_env_infos, total_num_steps)

    @torch.no_grad()
    def render(self):
        """Visualize the env."""
        envs = self.envs
        
        all_frames = []
        render_coverage = []
        render_win_rates = []
        render_rewards = []
        for episode in range(self.all_args.render_episodes):
            obs = envs.reset()
            episode_coverage = []
            if self.all_args.save_gifs:
                image = envs.render('rgb_array')[0][0]
                all_frames.append(image)
            else:
                envs.render('human')

            rnn_states = np.zeros((self.n_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
            
            episode_rewards = []
            
            for step in range(self.episode_length):
                calc_start = time.time()

                self.trainer.prep_rollout()
                action, rnn_states = self.trainer.policy.act(np.concatenate(obs),
                                                    np.concatenate(rnn_states),
                                                    np.concatenate(masks),
                                                    deterministic=True)
                actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
                rnn_states = np.array(np.split(_t2n(rnn_states), self.n_rollout_threads))

                if envs.action_space[0].__class__.__name__ == 'MultiDiscrete':
                    for i in range(envs.action_space[0].shape):
                        uc_actions_env = np.eye(envs.action_space[0].high[i]+1)[actions[:, :, i]]
                        if i == 0:
                            actions_env = uc_actions_env
                        else:
                            actions_env = np.concatenate((actions_env, uc_actions_env), axis=2)
                elif envs.action_space[0].__class__.__name__ == 'Discrete':
                    actions_env = np.squeeze(np.eye(envs.action_space[0].n)[actions], 2)
                else:
                    raise NotImplementedError

                # Obser reward and next obs
                obs, rewards, dones, infos = envs.step(actions_env)
                episode_rewards.append(rewards)

                cov = compute_coverage_rate(
                    obs,
                    num_agents=self.num_agents,
                    num_landmarks=getattr(self.all_args, "num_landmarks", self.num_agents),
                )
                episode_coverage.append(cov)

                rnn_states[dones == True] = np.zeros(((dones == True).sum(), self.recurrent_N, self.hidden_size), dtype=np.float32)
                masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
                masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)

                if self.all_args.save_gifs:
                    image = envs.render('rgb_array')[0][0]
                    all_frames.append(image)
                    calc_end = time.time()
                    elapsed = calc_end - calc_start
                    if elapsed < self.all_args.ifi:
                        time.sleep(self.all_args.ifi - elapsed)
                else:
                    envs.render('human')

            mean_ep_cov = float(np.mean(episode_coverage))
            render_coverage.append(mean_ep_cov)
            num_landmarks = getattr(self.all_args, "num_landmarks", self.num_agents)
            final_cov = float(episode_coverage[-2] * num_landmarks) if len(episode_coverage) >= 2 else 0.0
            
            win_rates = []
            if self.all_args.scenario_name == "simple_tag_adapt":
                for info in infos:
                    if 'is_success' in info[0].keys():
                        win_rates.append(1 if info[0]['is_success'] else 0)
                if len(win_rates) > 0:
                    render_win_rates.append(np.mean(win_rates))
            
            avg_rew = np.mean(np.sum(np.array(episode_rewards), axis=0))
            render_rewards.append(avg_rew)
            if self.all_args.scenario_name == "simple_spread":
                print("average episode rewards is: " + str(avg_rew) + f"  coverage: {mean_ep_cov:.3f}  final landmarks: {final_cov:.2f}")
            elif self.all_args.scenario_name == "simple_tag_adapt":
                win_rate_str = f"  win rate: {np.mean(win_rates)*100:.2f}%" if len(win_rates) > 0 else ""
                print(f"average episode rewards is: {avg_rew:.3f}{win_rate_str}")
            else:
                print(f"average episode rewards is: {avg_rew:.3f}")

        rew_mean = np.mean(render_rewards) if len(render_rewards) > 0 else 0.0
        rew_std_err = np.std(render_rewards) / np.sqrt(max(1, len(render_rewards)))
        print(f"  Mean reward   : {rew_mean:.3f} ± {rew_std_err:.3f}")

        if self.all_args.scenario_name == "simple_spread":
            print(f"  Mean coverage : {np.mean(render_coverage):.3f} ± {np.std(render_coverage):.3f}")
        elif self.all_args.scenario_name == "simple_tag_adapt":
            if len(render_win_rates) > 0:
                win_rate_mean = np.mean(render_win_rates) * 100
                win_rate_std = (np.std(render_win_rates) * 100) / np.sqrt(max(1, len(render_win_rates)))
                print(f"  Mean win rate : {win_rate_mean:.2f} ± {win_rate_std:.2f} (%)")

        if self.all_args.save_gifs:
            imageio.mimsave(str(self.gif_dir) + '/render.gif', all_frames, duration=self.all_args.ifi)
