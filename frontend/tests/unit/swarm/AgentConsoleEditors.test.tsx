/**
 * Agent Console editors — SystemPromptEditor / ToolsMultiSelect / StageSelect /
 * GovernanceBanner. Pure, fast; each commits via its callback.
 */
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { GovernanceBanner } from '@/components/swarm/assistant/agentconsole/GovernanceBanner';
import { SystemPromptEditor } from '@/components/swarm/assistant/agentconsole/SystemPromptEditor';
import { ToolsMultiSelect } from '@/components/swarm/assistant/agentconsole/ToolsMultiSelect';
import { StageSelect } from '@/components/swarm/assistant/agentconsole/StageSelect';

describe('GovernanceBanner', () => {
  it('warns about systems whose governance is off', () => {
    render(<GovernanceBanner governance={{ assistant: true, tribunal: false, discovery: false }} />);
    expect(screen.getByText(/inert/)).toBeInTheDocument();
    expect(screen.getByText('Tribunal, Discovery')).toBeInTheDocument();
  });

  it('confirms when all systems are governed', () => {
    render(<GovernanceBanner governance={{ assistant: true, tribunal: true, discovery: true }} />);
    expect(screen.getByText(/edits take effect immediately/i)).toBeInTheDocument();
  });
});

describe('SystemPromptEditor', () => {
  it('commits the edited prompt (dirty-gated)', async () => {
    const onSave = vi.fn();
    const user = userEvent.setup();
    render(<SystemPromptEditor value="base" onSave={onSave} />);
    const save = screen.getByRole('button', { name: /save prompt/i });
    expect(save).toBeDisabled(); // not dirty yet
    await user.clear(screen.getByRole('textbox'));
    await user.type(screen.getByRole('textbox'), 'new prompt');
    await user.click(save);
    expect(onSave).toHaveBeenCalledWith('new prompt');
  });
});

describe('ToolsMultiSelect', () => {
  it('toggles a tool + commits the new set', async () => {
    const onSave = vi.fn();
    const user = userEvent.setup();
    render(<ToolsMultiSelect value={['kg_search']} available={['kg_search', 'kg_stats']} onSave={onSave} />);
    await user.click(screen.getByRole('button', { name: 'kg_stats' }));
    await user.click(screen.getByRole('button', { name: /save tools/i }));
    expect(onSave).toHaveBeenCalledTimes(1);
    expect(onSave.mock.calls[0][0].sort()).toEqual(['kg_search', 'kg_stats']);
  });
});

describe('StageSelect', () => {
  it('commits on change', async () => {
    const onChange = vi.fn();
    const user = userEvent.setup();
    render(<StageSelect value="market_sweep" stages={['market_sweep', 'geo_audit_vision']} onChange={onChange} />);
    await user.selectOptions(screen.getByRole('combobox'), 'geo_audit_vision');
    expect(onChange).toHaveBeenCalledWith('geo_audit_vision');
  });

  it('renders nothing without stages', () => {
    const { container } = render(<StageSelect value={null} stages={[]} onChange={() => {}} />);
    expect(container).toBeEmptyDOMElement();
  });
});
